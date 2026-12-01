// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/assembly_registry.h"
#include "lib/loomify/architectures/lfm2.h"
#include "lib/loomify/configuration_internal.h"
#include "lib/loomify/architectures/layer_values.h"
namespace hrx::loomify_gguf::internal {
bool EmitLfm2Backbone(const model::ModelDescriptor &m, const std::string &asset,
                      const ConfigurationSettings &s, ConfigurationFacts *out,
                      std::string *error) {
  if (!out || asset.empty())
    return Fail(error,
                "configuration requires output and source asset identity");
  const bool routed = m.family == "lfm2moe";
  if ((routed && (!m.routed_experts || m.routed_experts->expert_count != 64 ||
                  m.routed_experts->experts_per_token != 4 ||
                  m.routed_experts->feed_forward_width != 1536 ||
                  m.routed_experts->leading_dense_layers != 2 ||
                  m.routed_experts->shared_feed_forward_width)) ||
      (!routed && m.routed_experts))
    return Fail(error, "unsupported LFM2 routed expert profile");
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  if ((m.family != "lfm2" && !routed) || m.layers.empty() ||
      m.layers.size() > 64 || E != 2048 || !V || V > 262144 || H != 64 ||
      m.value_head_width != H || m.rope.width != H || m.ssm ||
      !m.short_convolution || m.short_convolution->width != E ||
      m.short_convolution->kernel != 3 ||
      m.short_convolution->history_rows != 2 || m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear") ||
      !PositiveF32(m.rms_epsilon) || !PositiveF32(m.rope.base) ||
      m.rope.base < 1)
    return Fail(error, "unsupported LFM2 geometry, convolution or rotary");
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
    return Fail(error, "unsupported LFM2 attention head geometry");
  const auto Q = sizes.query_width, KV = sizes.key_width;
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.CanonicalProjection(m.globals, "output", E, V, {}, &output) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return false;
  std::vector<std::vector<uint64_t>> info, attention, ffn, conv, experts;
  uint64_t na = 0, nc = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto F = l.feed_forward_width;
    if (l.index != i || l.query_heads != QH || !F || F > 32768 || F % 256 ||
        l.recurrent_ordinal)
      return Fail(error, "unsupported LFM2 layer identity or FFN geometry");
    for (const char *role : {"input_norm", "ffn_norm"})
      if (!p.Tensor(l.tensors, role, E, 1, {0}, l.index))
        return false;
    if (routed && i >= m.routed_experts->leading_dense_layers) {
      const uint64_t X = 64, EF = 1536;
      if (!p.Tensor(l.tensors, "expert_router", E, X, {0}, l.index, 2) ||
          !p.Tensor(l.tensors, "expert_correction_bias", X, 1, {0}, l.index,
                    1) ||
          !p.TensorShape(l.tensors, "expert_gate", {E, EF, X}, {12, 13, 14, 8},
                         l.index) ||
          !p.TensorShape(l.tensors, "expert_up", {E, EF, X}, {12, 13, 14, 8},
                         l.index) ||
          !p.TensorShape(l.tensors, "expert_down", {EF, E, X},
                         {12, 13, 14, 8, 6}, l.index))
        return false;
      const auto &g = *Role(l.tensors, "expert_gate");
      const auto &u = *Role(l.tensors, "expert_up");
      const auto &d = *Role(l.tensors, "expert_down");
      AppendExpertRow(experts,
                      {E, EF, X, g.storage_type, u.storage_type, d.storage_type,
                       g.byte_size, u.byte_size, d.byte_size});
      ffn.push_back(std::vector<uint64_t>(7, 0));
      for (const char *role : {"ffn_gate", "ffn_up", "ffn_down"})
        if (Role(l.tensors, role))
          return Fail(error, "unexpected dense LFM2MoE role");
    } else {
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
      experts.push_back(std::vector<uint64_t>(6, 0));
      for (const char *role : {"expert_router", "expert_correction_bias",
                               "expert_gate", "expert_up", "expert_down"})
        if (Role(l.tensors, role))
          return Fail(error, "unexpected routed LFM2 dense role");
    }
    if (l.kind == model::LayerKind::kShortConvolution) {
      if (l.kv_heads || l.attention_ordinal || l.attention_window ||
          !l.convolution_ordinal || *l.convolution_ordinal != nc)
        return Fail(error, "invalid LFM2 short-convolution ordinal or routing");
      CanonicalProjectionFacts in, out;
      if (!p.Tensor(l.tensors, "convolution", 3, E, {0}, l.index) ||
          !p.CanonicalProjection(l.tensors, "convolution_input", E, 3 * E,
                                 l.index, &in) ||
          !p.CanonicalProjection(l.tensors, "convolution_output", E, E, l.index,
                                 &out))
        return false;
      info.push_back({1, nc++, 0});
      attention.push_back(std::vector<uint64_t>(8, 0));
      if (!BuildShortConvConfig(p,
                                {E, 3 * E, m.short_convolution->kernel,
                                 in.storage_tag, out.storage_tag,
                                 in.weight_bytes, out.weight_bytes},
                                conv))
        return false;
    } else if (l.kind == model::LayerKind::kAttention) {
      if (l.kv_heads != KH || l.convolution_ordinal || !l.attention_ordinal ||
          *l.attention_ordinal != na || l.rope_base != m.rope.base ||
          l.attention_window || (l.rope_width && l.rope_width != H))
        return Fail(error, "invalid LFM2 attention ordinal, window or rotary");
      CanonicalProjectionFacts q, k, v, o;
      if (!p.Tensor(l.tensors, "query_norm", H, 1, {0}, l.index) ||
          !p.Tensor(l.tensors, "key_norm", H, 1, {0}, l.index) ||
          !p.CanonicalProjection(l.tensors, "query", E, Q, l.index, &q) ||
          !p.CanonicalProjection(l.tensors, "key", E, KV, l.index, &k) ||
          !p.CanonicalProjection(l.tensors, "value", E, KV, l.index, &v) ||
          !p.CanonicalProjection(l.tensors, "attention_output", Q, E, l.index,
                                 &o))
        return false;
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
      return Fail(error, "unsupported LFM2 layer kind");
  }
  if (!na || !nc)
    return Fail(error, "LFM2 requires attention and convolution layers");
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
      !ComputeShortConvSizes(3, E, &convolution, nullptr) ||
      !Product(na, storage.layer_bytes, &kvbytes) ||
      !Product(nc, convolution.history_bytes, &historybytes) ||
      !Sum(header, 255, &historybase) ||
      !Sum(historybase & ~uint64_t(255), historybytes, &base) ||
      !Sum(base, kvbytes, &arena_end))
    return Fail(error, "LFM2 state extent overflow");
  historybase &= ~uint64_t(255);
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
           {"history_capacity", history},
           {"embedding_weight_bytes", embedding.weight_bytes},
           {"embedding_tag", embedding.storage_tag},
           {"output_weight_bytes", output.weight_bytes},
           {"output_tag", output.storage_tag},
           {"tied_output", m.output_tied_to_embedding}})
    p.Index(std::string("lfm2.model.") + fact.first, fact.second);
  p.Real("lfm2.model.rms_epsilon", float(m.rms_epsilon));
  p.Real("lfm2.model.attention_scale", float(1 / std::sqrt(double(H))));
  p.Real("lfm2.model.rope_log_step", float(-2 * std::log(m.rope.base) / H));
  p.Index("runner.lfm2.prefill_token_count", s.token_capacity);
  p.Index("lfm2.shortconv.taps", 3);
  p.Index("lfm2.shortconv.history_base", historybase, "offset");
  p.Index("lfm2.attention.cache_capacity", s.context_capacity);
  p.Index("lfm2.attention.pool_capacity", pool);
  p.Index("lfm2.attention.cache_base", base, "offset");
  p.Index("lfm2.attention.map_origin", 2048, "offset");
  p.Index("qwen38.greedy_argmax.output_capacity", V);
  p.OrdinaryPreparation(E, na, KV, history, s.token_capacity,
                        s.context_capacity, pool, base, 2048, historybase,
                        historybytes);
  p.ProjectionCapacities();
  p.Lookup("loomify.config.layer_info", info);
  p.Lookup("loomify.config.layer_attention", attention);
  p.Lookup("loomify.config.layer_ffn", ffn);
  if (routed) {
    p.Index("lfm2moe.model.leading_dense_layers",
            m.routed_experts->leading_dense_layers);
    p.Lookup("loomify.config.layer_experts", experts);
  }
  p.Lookup("loomify.config.layer_conv", conv);
  // Distinct tensors in the same checkpoint member must not overlap; the tied
  // head shares one identity already checked by Producer::Tensor.
  std::vector<std::tuple<uint32_t, uint64_t, uint64_t>> ranges;
  for (const auto &entry : p.identities) {
    const auto &t = entry.second;
    ranges.push_back(
        {t.source_member, t.absolute_offset, t.absolute_offset + t.byte_size});
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (std::get<0>(ranges[i]) == std::get<0>(ranges[i - 1]) &&
        std::get<1>(ranges[i]) < std::get<2>(ranges[i - 1]))
      return Fail(error, "overlapping LFM2 tensor byte ranges");
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
bool EmitLfm2(const model::ModelDescriptor &m, const std::string &asset,
              const ConfigurationSettings &s, ConfigurationFacts *out,
              std::string *error) {
  if (m.family != "lfm2")
    return Fail(error, "invalid dense LFM2 family");
  return EmitLfm2Backbone(m, asset, s, out, error);
}
} // namespace hrx::loomify_gguf::internal
