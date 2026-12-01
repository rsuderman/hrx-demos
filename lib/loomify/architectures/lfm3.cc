// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/assembly_registry.h"
#include "lib/loomify/configuration_internal.h"
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/architectures/lfm3_internal.h"
namespace hrx::loomify_gguf::internal {
bool EmitLfm3Family(const model::ModelDescriptor &m, const std::string &asset,
                    const ConfigurationSettings &settings,
                    Lfm3Execution execution, ConfigurationFacts *out,
                    std::string *error) {
  const bool decision = execution == Lfm3Execution::kD1Decision;
  auto s = settings;
  if (decision)
    s.token_capacity = s.context_capacity;
  if (!out || asset.empty())
    return Fail(error,
                "configuration requires output and source asset identity");
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  if (m.family != (decision ? "lfm3-d1" : "lfm3") ||
      bool(m.decision) != decision || m.layers.empty() ||
      m.layers.size() > 64 || E < 1024 || E > 8192 || E % 1024 || !V ||
      V > 262144 || H != 128 || m.value_head_width != H || m.rope.width != H ||
      m.ssm || !m.short_convolution || m.short_convolution->width != E ||
      m.short_convolution->kernel != 7 ||
      m.short_convolution->history_rows != 6 || m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear") ||
      !PositiveF32(m.rms_epsilon) || !PositiveF32(m.rope.base) ||
      m.rope.base < 1)
    return Fail(error, "unsupported LFM3 geometry, convolution or rotary");
  const auto QH = m.layers.front().query_heads;
  uint64_t KH = 0;
  for (const auto &l : m.layers)
    if (l.kind == model::LayerKind::kAttention) {
      KH = l.kv_heads;
      break;
    }
  AttentionSizes sizes;
  if (!QH || QH > 128 || !KH || KH > QH || QH % KH ||
      !ComputeAttentionSizes(QH, KH, H, H, &sizes, nullptr) ||
      sizes.query_width > 32768)
    return Fail(error, "unsupported LFM3 attention head geometry");
  const auto Q = sizes.query_width, KV = sizes.key_width;
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding))
    return false;
  if (decision) {
    const auto *head = Role(m.globals, "output");
    if (!head || head->storage_type != 14 ||
        !p.Tensor(m.globals, "output", E, V, {14}, {}, 2))
      return false;
    output = {14, head->byte_size, E, V};
  } else if (!p.CanonicalProjection(m.globals, "output", E, V, {}, &output))
    return false;
  if (!p.Tensor(m.globals, "output_norm", E, 1, {0}) ||
      !p.Tensor(m.globals, "rope_frequencies", H / 2, 1, {0}))
    return false;
  std::vector<std::vector<uint64_t>> info, attention, attention_gate, ffn, conv;
  uint64_t na = 0, nc = 0;
  double localbase = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto F = l.feed_forward_width;
    if (l.index != i || l.query_heads != QH || !F || F > 32768 || F % 256 ||
        l.recurrent_ordinal)
      return Fail(error, "unsupported LFM3 layer identity or FFN geometry");
    for (const char *role :
         {"input_norm", "attention_post_norm", "ffn_norm", "ffn_post_norm"})
      if (!p.Tensor(l.tensors, role, E, 1, {0}, l.index))
        return false;
    CanonicalProjectionFacts g, u, d;
    if (!p.CanonicalProjection(l.tensors, "ffn_gate", E, F, l.index, &g) ||
        !p.CanonicalProjection(l.tensors, "ffn_up", E, F, l.index, &u) ||
        !p.CanonicalProjection(l.tensors, "ffn_down", F, E, l.index, &d))
      return false;
    if (!BuildFfnConfig(p,
                        {E, F, g.storage_tag, u.storage_tag, d.storage_tag,
                         g.weight_bytes, u.weight_bytes, d.weight_bytes},
                        ffn))
      return false;
    if (l.kind == model::LayerKind::kShortConvolution) {
      if (l.kv_heads || l.attention_ordinal || l.attention_window ||
          !l.convolution_ordinal || *l.convolution_ordinal != nc)
        return Fail(error, "invalid LFM3 short-convolution ordinal or routing");
      CanonicalProjectionFacts in, out;
      if (!p.Tensor(l.tensors, "convolution", 7, E, {0}, l.index) ||
          !p.CanonicalProjection(l.tensors, "convolution_input", E, 3 * E,
                                 l.index, &in) ||
          !p.CanonicalProjection(l.tensors, "convolution_output", E, E, l.index,
                                 &out))
        return false;
      info.push_back({1, nc++, 0});
      attention.push_back(std::vector<uint64_t>(8, 0));
      attention_gate.push_back({0, 0});
      if (!BuildShortConvConfig(p,
                                {E, 3 * E, m.short_convolution->kernel,
                                 in.storage_tag, out.storage_tag,
                                 in.weight_bytes, out.weight_bytes},
                                conv))
        return false;
    } else if (l.kind == model::LayerKind::kAttention) {
      if (l.kv_heads != KH || l.convolution_ordinal || !l.attention_ordinal ||
          *l.attention_ordinal != na || !PositiveF32(l.rope_base) ||
          l.rope_base < 1 || l.attention_window > 262144)
        return Fail(error, "invalid LFM3 attention ordinal, window or rotary");
      if (l.attention_window) {
        if (localbase && localbase != l.rope_base)
          return Fail(error, "inconsistent LFM3 local rotary bases");
        localbase = l.rope_base;
      } else if (l.rope_base != m.rope.base)
        return Fail(error, "inconsistent LFM3 global rotary base");
      CanonicalProjectionFacts q, k, v, o;
      if (!p.Tensor(l.tensors, "query_norm", H, 1, {0}, l.index) ||
          !p.Tensor(l.tensors, "key_norm", H, 1, {0}, l.index) ||
          !p.Tensor(l.tensors, "attention_gate", E, QH, {}, l.index, 2) ||
          !p.CanonicalProjection(l.tensors, "query", E, Q, l.index, &q) ||
          !p.CanonicalProjection(l.tensors, "key", E, KV, l.index, &k) ||
          !p.CanonicalProjection(l.tensors, "value", E, KV, l.index, &v) ||
          !p.CanonicalProjection(l.tensors, "attention_output", Q, E, l.index,
                                 &o))
        return false;
      const auto &gate = *Role(l.tensors, "attention_gate");
      if (gate.storage_type != 0) {
        CanonicalProjectionFacts checked;
        if (!CheckCanonicalProjection(gate, E, QH, &checked, error))
          return false;
        p.Projection(gate, E, QH);
      }
      attention_gate.push_back({gate.storage_type, gate.byte_size});
      info.push_back({0, na++, l.attention_window});
      conv.push_back(std::vector<uint64_t>(4, 0));
      if (!BuildAttentionConfig(p,
                                {E, Q, KV, KV, Q, q.storage_tag, k.storage_tag,
                                 v.storage_tag, o.storage_tag, q.weight_bytes,
                                 k.weight_bytes, v.weight_bytes,
                                 o.weight_bytes},
                                attention))
        return false;
    } else
      return Fail(error, "unsupported LFM3 layer kind");
  }
  if (!na || !nc)
    return Fail(error, "LFM3 requires attention and convolution layers");
  if (!localbase)
    localbase = m.rope.base;
  for (const auto &fact : std::vector<std::pair<const char *, uint64_t>>{
           {"hidden_size", E},
           {"vocabulary_size", V},
           {"layer_count", m.layers.size()},
           {"attention_layer_count", na},
           {"query_size", Q},
           {"kv_size", KV},
           {"query_heads", QH},
           {"kv_heads", KH},
           {"head_size", H},
           {"embedding_weight_bytes", embedding.weight_bytes},
           {"embedding_tag", embedding.storage_tag},
           {"output_weight_bytes", output.weight_bytes},
           {"output_tag", output.storage_tag},
           {"tied_output", m.output_tied_to_embedding}})
    p.Index(std::string("lfm3.model.") + fact.first, fact.second);
  p.Real("lfm3.model.rms_epsilon", float(m.rms_epsilon));
  p.Real("lfm3.model.post_rms_epsilon", float(m.rms_epsilon));
  p.Real("lfm3.model.attention_scale", float(1 / std::sqrt(double(H))));
  p.Real("lfm3.model.rope_log_step", float(-2 * std::log(m.rope.base) / H));
  p.Real("lfm3.model.rope_log_step_swa", float(-2 * std::log(localbase) / H));
  if (decision) {
    uint64_t ids_bytes, ranges_bytes, ranges_origin, questions_origin,
        groups_origin, labels_origin, input_bytes;
    if (!Product(s.context_capacity, 4, &ids_bytes) ||
        !Product(s.context_capacity, 12, &ranges_bytes) ||
        !Sum(16, ids_bytes, &ranges_origin) ||
        !Sum(ranges_origin, ranges_bytes, &questions_origin) ||
        !Sum(questions_origin, 32 * 12, &groups_origin) ||
        !Sum(groups_origin, 256 * 8, &labels_origin) ||
        !Sum(labels_origin, 2048 * 8, &input_bytes))
      return Fail(error, "D1 packet extent overflow");
    p.Index("d1.model.token_capacity", s.context_capacity);
    p.Index("d1.model.question_capacity", 32);
    p.Index("d1.model.group_capacity", 256);
    p.Index("d1.model.label_capacity", 2048);
    p.Real("d1.model.temperature", float(m.decision->noul_temperature));
    p.Index("d1.packet.ids_origin", 16, "offset");
    p.Index("d1.packet.token_ranges_origin", ranges_origin, "offset");
    p.Index("d1.packet.question_ranges_origin", questions_origin, "offset");
    p.Index("d1.packet.group_ranges_origin", groups_origin, "offset");
    p.Index("d1.packet.label_records_origin", labels_origin, "offset");
    p.Index("d1.packet.input_bytes", input_bytes, "offset");
    p.Index("d1.packet.output_bytes", 256 * 4, "offset");
  } else {
    OrdinaryLayout layout;
    if (!ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &layout,
                               error))
      return false;
    const auto history = layout.history_capacity, pool = layout.pool_capacity;
    const auto header = layout.cache_base;
    uint64_t kvbytes, historybytes, historybase, base, arena_end;
    KvStorageSizes storage;
    ShortConvSizes convolution;
    if (!ComputeKvStorageSizes(KV, KV, pool, 2, &storage, nullptr) ||
        !ComputeShortConvSizes(7, E, &convolution, nullptr) ||
        !Product(na, storage.layer_bytes, &kvbytes) ||
        !Product(nc, convolution.history_bytes, &historybytes) ||
        !Sum(header, 255, &historybase) ||
        !Sum(historybase & ~uint64_t(255), historybytes, &base) ||
        !Sum(base, kvbytes, &arena_end))
      return Fail(error, "LFM3 state extent overflow");
    historybase &= ~uint64_t(255);
    p.Index("lfm3.model.history_capacity", history);
    p.Index("runner.lfm3.prefill_token_count", s.token_capacity);
    p.Index("lfm3.shortconv.taps", 7);
    p.Index("lfm3.shortconv.history_base", historybase, "offset");
    p.Index("lfm3.attention.cache_capacity", s.context_capacity);
    p.Index("lfm3.attention.pool_capacity", pool);
    p.Index("lfm3.attention.cache_base", base, "offset");
    p.Index("lfm3.attention.map_origin", 2048, "offset");
    p.Index("qwen38.greedy_argmax.output_capacity", V);
    p.OrdinaryPreparation(E, na, KV, history, s.token_capacity,
                          s.context_capacity, pool, base, 2048, historybase,
                          historybytes);
  }
  p.ProjectionCapacities();
  p.Lookup("loomify.config.layer_info", info);
  p.Lookup("loomify.config.layer_attention", attention);
  p.Lookup("loomify.config.layer_attention_gate", attention_gate);
  p.Lookup("loomify.config.layer_ffn", ffn);
  p.Lookup("loomify.config.layer_conv", conv);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
bool EmitLfm3(const model::ModelDescriptor &m, const std::string &asset,
              const ConfigurationSettings &s, ConfigurationFacts *out,
              std::string *error) {
  return EmitLfm3Family(m, asset, s, Lfm3Execution::kCausalText, out, error);
}
} // namespace hrx::loomify_gguf::internal
