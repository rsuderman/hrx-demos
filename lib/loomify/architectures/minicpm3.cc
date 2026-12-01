// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitMiniCpm3(const model::ModelDescriptor &m, const std::string &asset,
                  const ConfigurationSettings &s, ConfigurationFacts *out,
                  std::string *error) {
  constexpr uint64_t E = 2560, V = 73448, F = 6400, H = 128, KV = 5120;
  if (!out || asset.empty() || m.family != "minicpm3" ||
      m.embedding_width != E || m.vocabulary_size != V ||
      m.layers.size() != 62 || m.key_head_width != 96 ||
      m.value_head_width != 64 || !m.low_rank_attention ||
      m.low_rank_attention->query_rank != 768 ||
      m.low_rank_attention->kv_rank != 256 || m.rope.width != 32 ||
      m.rope.base != 10000 || m.rope.original_context != 32768 ||
      m.rope.scaling_kind != "linear" || m.rope.scaling_factor != 1 ||
      m.rope.longrope_amplitude != 1 || m.training_context != 32768 ||
      s.context_capacity > 32768 || m.rms_epsilon != double(float(1e-5)) ||
      m.vision_language || m.ssm || m.short_convolution || m.routed_experts ||
      !m.output_tied_to_embedding)
    return Fail(error,
                "unsupported MiniCPM3 low-rank geometry or scalar profile");
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      embedding.storage_tag != 14 ||
      !p.Tensor(m.globals, "output", E, V, {14}) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}) ||
      !p.Tensor(m.globals, "rope_factors_short", 16, 1, {0}) ||
      !p.Tensor(m.globals, "rope_factors_long", 16, 1, {0}))
    return false;
  const auto &emb = *Role(m.globals, "token_embedding");
  const auto &head = *Role(m.globals, "output");
  if (!SameTensor(emb, head))
    return Fail(error, "MiniCPM3 tied output must alias original embedding");
  p.Projection(head, E, V);
  ConfigRows attention, ffn;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.attention_ordinal != i || l.recurrent_ordinal ||
        l.convolution_ordinal || l.query_heads != 40 || l.kv_heads != 40 ||
        l.feed_forward_width != F || l.attention_window ||
        l.rope_base != 10000 || l.rope_width != 32 || !l.rope_enabled)
      return Fail(error, "unsupported MiniCPM3 layer schedule");
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, i) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, i) ||
        !p.Tensor(l.tensors, "query_a_norm", 768, 1, {0}, i) ||
        !p.Tensor(l.tensors, "kv_a_norm", 256, 1, {0}, i))
      return false;
    for (const auto &item :
         std::vector<std::tuple<const char *, uint64_t, uint64_t>>{
             {"query_a", E, 768},
             {"query_b", 768, 3840},
             {"kv_a", E, 288},
             {"kv_b", 256, 5120},
             {"attention_output", 2560, E}}) {
      const auto *role = std::get<0>(item);
      const auto input = std::get<1>(item), output = std::get<2>(item);
      CanonicalProjectionFacts checked;
      if (!p.Tensor(l.tensors, role, input, output, {12}, i) ||
          !CheckCanonicalProjection(*Role(l.tensors, role), input, output,
                                    &checked, error))
        return false;
    }
    const auto &qa = *Role(l.tensors, "query_a"),
               &qb = *Role(l.tensors, "query_b"),
               &ka = *Role(l.tensors, "kv_a"), &kb = *Role(l.tensors, "kv_b"),
               &output = *Role(l.tensors, "attention_output");
    const LowRankAttentionValues values{E,
                                        768,
                                        3840,
                                        256,
                                        288,
                                        5120,
                                        2560,
                                        qa.storage_type,
                                        qb.storage_type,
                                        ka.storage_type,
                                        kb.storage_type,
                                        output.storage_type,
                                        qa.byte_size,
                                        qb.byte_size,
                                        ka.byte_size,
                                        kb.byte_size,
                                        output.byte_size};
    if (!BuildLowRankAttentionConfig(p, values, attention))
      return false;
    for (const auto *role : {"ffn_gate", "ffn_up"}) {
      const auto *t = Role(l.tensors, role);
      if (!t || t->storage_type != 12)
        return Fail(error, "MiniCPM3 requires Q4K gate/up");
    }
    if (!BindFfnProjections(p, l, E, {12, 14}, ffn))
      return false;
  }
  OrdinaryLayout layout;
  if (!ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &layout,
                             error))
    return false;
  const auto history = layout.history_capacity;
  const auto pool = layout.pool_capacity;
  p.Index("minicpm3.model.hidden_size", E);
  p.Index("minicpm3.model.vocabulary_size", V);
  p.Index("minicpm3.model.layer_count", 62);
  p.Index("minicpm3.model.query_heads", 40);
  p.Index("minicpm3.model.kv_heads", 40);
  p.Index("minicpm3.model.key_head_size", 96);
  p.Index("minicpm3.model.value_head_size", 64);
  p.Index("minicpm3.model.physical_head_size", H);
  p.Index("minicpm3.model.kv_size", KV);
  p.Index("minicpm3.model.embedding_tag", 14);
  p.Index("minicpm3.model.embedding_weight_bytes", embedding.weight_bytes);
  p.Index("minicpm3.model.output_weight_bytes", head.byte_size);
  p.Real("minicpm3.model.rms_epsilon", float(m.rms_epsilon));
  p.Real("minicpm3.model.rope_log_step", float(-2 * std::log(10000.0) / 32));
  p.Real("minicpm3.model.attention_scale", 1.0f / std::sqrt(96.0f));
  p.Real("minicpm3.model.residual_scale", 1.4f / std::sqrt(62.0f));
  p.Index("runner.minicpm3.prefill_token_count", s.token_capacity);
  p.Index("minicpm3.attention.cache_capacity", s.context_capacity);
  p.Index("minicpm3.attention.pool_capacity", pool);
  p.Index("minicpm3.attention.cache_base", layout.cache_base, "offset");
  p.Index("minicpm3.attention.map_origin", 2048, "offset");
  p.Index("qwen38.greedy_argmax.output_capacity", V);
  p.OrdinaryPreparation(E, 62, KV, history, s.token_capacity,
                        s.context_capacity, pool, layout.cache_base, 2048);
  p.ProjectionCapacities();
  p.Lookup("loomify.config.minicpm3_attention", attention);
  p.Lookup("loomify.config.layer_ffn", ffn);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
