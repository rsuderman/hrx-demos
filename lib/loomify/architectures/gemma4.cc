// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration_internal.h"
#include "lib/loomify/padded_attention.h"
namespace hrx::loomify_gguf::internal {
bool ReadGemma4SourceFacts(FILE *file, uint64_t size, model::ModelDescriptor *m,
                           std::string *error) {
  if (!m || m->family != "gemma4")
    return Fail(error, "invalid Gemma4 source facts");
  const auto *frequency = Role(m->globals, "rope_frequencies");
  uint64_t pairs = 0;
  if (!frequency)
    return Fail(error, "missing Gemma4 frequency source role");
  if (!ReadProportionalRotaryPairs(file, size, *frequency, m->key_head_width,
                                   &pairs, error))
    return false;
  m->rope.proportional_pairs = pairs;
  if (error)
    error->clear();
  return true;
}
bool EmitGemma4(const model::ModelDescriptor &m, const std::string &asset,
                const ConfigurationSettings &s, ConfigurationFacts *out,
                std::string *error) {
  if (!out || asset.empty())
    return Fail(error, "Gemma4 requires output and source identity");
  const auto E = m.embedding_width, V = m.vocabulary_size;
  if (m.family != "gemma4" || E != 2816 || V != 262144 ||
      m.layers.size() != 30 || m.key_head_width != 512 ||
      m.value_head_width != 512 || m.rope.width != 512 ||
      !m.rope.proportional_pairs || m.rope.proportional_pairs > 256 ||
      m.final_logit_softcap != 30 || !m.output_tied_to_embedding || m.ssm ||
      m.short_convolution || m.vision_language || !m.routed_experts ||
      m.routed_experts->expert_count != 128 ||
      m.routed_experts->experts_per_token != 8 ||
      m.routed_experts->feed_forward_width != 704 ||
      m.routed_experts->shared_feed_forward_width ||
      m.routed_experts->leading_dense_layers || !PositiveF32(m.rms_epsilon) ||
      (!PositiveF32(m.rope.base) || m.rope.base < 1) ||
      m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear"))
    return Fail(error,
                "unsupported Gemma4 routed profile or missing source facts");
  Producer p;
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.CanonicalProjection(m.globals, "output", E, V, {}, &output) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}) ||
      !p.Tensor(m.globals, "rope_frequencies", 256, 1, {0}))
    return false;
  const auto history = std::max<uint64_t>(s.token_capacity, 129),
             pool = (s.context_capacity + 63) / 64 * 64,
             base = 768 + 4 * history;
  std::vector<PaddedAttentionLayer> layers;
  double local_base = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool local = l.attention_window != 0;
    const uint64_t H = local ? 256 : 512, KH = local ? 8 : 2;
    if ((l.attention_window != 0) != (i % 6 != 5) || l.index != i ||
        l.kind != model::LayerKind::kAttention || l.attention_ordinal != i ||
        l.recurrent_ordinal || l.convolution_ordinal || l.query_heads != 16 ||
        l.kv_heads != KH || l.key_head_width != H || l.value_head_width != H ||
        l.rope_width != H || l.feed_forward_width != 2112 ||
        (local && l.attention_window != 1024) ||
        (!PositiveF32(l.rope_base) || l.rope_base < 1) ||
        (!local && l.rope_base != m.rope.base))
      return Fail(error, "invalid Gemma4 mixed-width layer facts");
    if (local) {
      if (local_base && local_base != l.rope_base)
        return Fail(error, "inconsistent Gemma4 local rotary base");
      local_base = l.rope_base;
    }
    layers.push_back({H, l.query_heads, KH});
  }
  if (!local_base)
    return Fail(error, "Gemma4 base requires local layers");
  PaddedAttentionCache cache;
  if (!DerivePaddedAttentionCache(layers, pool, base, UINT64_MAX, true, &cache,
                                  error))
    return false;
  const auto M = cache.row_stride / 2;
  std::vector<std::vector<uint64_t>> geometry, attention, ffn, experts;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto H = l.key_head_width, Q = H * l.query_heads, KV = H * l.kv_heads,
               F = l.feed_forward_width;
    const bool local = l.attention_window != 0;
    for (const char *role :
         {"input_norm", "attention_post_norm", "ffn_norm", "ffn_post_norm",
          "expert_input_norm", "dense_branch_norm", "expert_branch_norm",
          "expert_router_scale"})
      if (!p.Tensor(l.tensors, role, E, 1, {0}, l.index))
        return false;
    if (!p.Tensor(l.tensors, "layer_output_scale", 1, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "query_norm", H, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "key_norm", H, 1, {0}, l.index))
      return false;
    CanonicalProjectionFacts q, k, v, o, g, u, d;
    if (!p.CanonicalProjection(l.tensors, "query", E, Q, l.index, &q) ||
        !p.CanonicalProjection(l.tensors, "key", E, KV, l.index, &k) ||
        !p.CanonicalProjection(l.tensors, "attention_output", Q, E, l.index,
                               &o))
      return false;
    if (local) {
      if (!p.CanonicalProjection(l.tensors, "value", E, KV, l.index, &v))
        return false;
    } else if (Role(l.tensors, "value"))
      return Fail(error, "Gemma4 global V must consume raw K");
    if (!p.CanonicalProjection(l.tensors, "ffn_gate", E, F, l.index, &g) ||
        !p.CanonicalProjection(l.tensors, "ffn_up", E, F, l.index, &u))
      return false;
    if (!p.Tensor(l.tensors, "ffn_down", F, E, {6, 8}, l.index, 2) ||
        !p.Tensor(l.tensors, "expert_router", E, 128, {0}, l.index, 2) ||
        !p.Tensor(l.tensors, "expert_down_scale", 128, 1, {0}, l.index) ||
        !p.TensorShape(l.tensors, "expert_gate_up", {E, 1408, 128}, {12},
                       l.index) ||
        !p.TensorShape(l.tensors, "expert_down", {704, E, 128}, {6, 8},
                       l.index))
      return false;
    const auto *down = Role(l.tensors, "ffn_down"),
               *gu = Role(l.tensors, "expert_gate_up"),
               *ed = Role(l.tensors, "expert_down");
    d = {down->storage_type, down->byte_size, F, E};
    experts.push_back(
        {gu->storage_type, ed->storage_type, gu->byte_size, ed->byte_size});
    geometry.push_back({H, l.query_heads, l.kv_heads, Q, KV, l.attention_window,
                        local ? H / 2 : m.rope.proportional_pairs,
                        cache.planes[i][0], cache.planes[i][1]});
    attention.push_back({q.storage_tag, k.storage_tag,
                         local ? v.storage_tag : 0, o.storage_tag,
                         q.weight_bytes, k.weight_bytes,
                         local ? v.weight_bytes : 0, o.weight_bytes});
    ffn.push_back({F, g.storage_tag, u.storage_tag, d.storage_tag,
                   g.weight_bytes, u.weight_bytes, d.weight_bytes});
  }
  for (const auto &fact : std::vector<std::pair<const char *, uint64_t>>{
           {"hidden_size", E},
           {"vocabulary_size", V},
           {"layer_count", m.layers.size()},
           {"embedding_tag", embedding.storage_tag},
           {"embedding_weight_bytes", embedding.weight_bytes},
           {"output_tag", output.storage_tag},
           {"output_weight_bytes", output.weight_bytes},
           {"cache_capacity", s.context_capacity},
           {"pool_capacity", pool},
           {"padded_kv_width", M},
           {"cache_bytes", cache.arena_end},
           {"map_count", (s.context_capacity + 63) / 64}})
    p.Index(std::string("gemma4.model.") + fact.first, fact.second);
  p.Index("runner.gemma4.prefill_token_count", s.token_capacity);
  p.Index("gemma4.model.map_origin", 2048, "offset");
  p.Real("gemma4.model.rms_epsilon", float(m.rms_epsilon));
  p.Real("gemma4.model.embedding_scale", float(std::sqrt(double(E))));
  p.Real("gemma4.model.local_rope_step",
         float(-2 * std::log(local_base) / 256));
  p.Real("gemma4.model.global_rope_step",
         float(-2 * std::log(m.rope.base) / 512));
  p.Real("gemma4.model.final_logit_softcap", float(m.final_logit_softcap));
  p.Index("qwen38.greedy_argmax.output_capacity", V);
  p.OrdinaryPreparation(E, m.layers.size(), M, history, s.token_capacity,
                        s.context_capacity, pool, base, 2048, 0);
  p.ProjectionCapacities();
  p.Lookup("loomify.config.layer_geometry", geometry);
  p.Lookup("loomify.config.layer_attention", attention);
  p.Lookup("loomify.config.layer_ffn", ffn);
  p.Lookup("loomify.config.layer_experts", experts);
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (const auto &x : p.identities)
    ranges.push_back({x.second.absolute_offset,
                      x.second.absolute_offset + x.second.byte_size});
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second)
      return Fail(error, "overlapping Gemma4 tensor ranges");
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
