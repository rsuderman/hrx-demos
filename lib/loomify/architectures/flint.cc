// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/assembly_registry.h"

namespace hrx::loomify_gguf::internal {
bool EmitFlint(const model::ModelDescriptor &m, const std::string &asset,
               const ConfigurationSettings &s, ConfigurationFacts *out,
               std::string *error) {
  if (!out || asset.empty())
    return Fail(error,
                "configuration requires output and source asset identity");
  if (m.family != "flint" || m.layers.empty() || m.layers.size() > 64 ||
      m.embedding_width != 2048 || !m.vocabulary_size ||
      m.vocabulary_size > 262144 || m.key_head_width != 128 ||
      m.value_head_width != 128 || m.rope.width != 128 ||
      m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear") ||
      !PositiveF32(m.rope.base) || m.rope.base <= 1 ||
      !PositiveF32(m.rms_epsilon) || m.ssm || m.short_convolution ||
      !m.routed_experts)
    return Fail(error, "unsupported Flint decoder geometry or rotary facts");
  const auto &e = *m.routed_experts;
  if (e.expert_count != 256 || e.experts_per_token != 6 ||
      e.feed_forward_width != 512 || e.shared_feed_forward_width != 1024 ||
      e.shared_expert_count != 2 || !e.leading_dense_layers ||
      e.leading_dense_layers >= m.layers.size())
    return Fail(error, "unsupported Flint expert/shared/leading-dense profile");
  const auto E = m.embedding_width, V = m.vocabulary_size;
  const auto QH = m.layers.front().query_heads, KH = m.layers.front().kv_heads;
  AttentionSizes sizes;
  if (!QH || QH > 128 || !KH || KH > QH || QH % KH ||
      !ComputeAttentionSizes(QH, KH, 128, 128, &sizes, nullptr) ||
      sizes.query_width > 32768)
    return Fail(error, "unsupported Flint attention head geometry");
  const auto Q = sizes.query_width, KV = sizes.key_width;
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.CanonicalProjection(m.globals, "output", E, V, std::nullopt,
                             &output) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return false;
  ConfigRows attention, dense, experts, shared, schedules, routers;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != QH || l.kv_heads != KH || l.rope_base != m.rope.base ||
        (l.rope_width && l.rope_width != 128) ||
        l.attention_window > m.training_context)
      return Fail(error, "unsupported Flint layer identity or attention facts");
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, i) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, i) ||
        !p.Tensor(l.tensors, "query_norm", 128, 1, {0}, i) ||
        !p.Tensor(l.tensors, "key_norm", 128, 1, {0}, i) ||
        !p.Tensor(l.tensors, "attention_sink", QH, 1, {0}, i) ||
        !BindOrdinaryAttentionMatrices(p, l, E, Q, KV, attention))
      return false;
    schedules.push_back({l.attention_window, l.rope_enabled ? 64u : 0u});
    if (i < e.leading_dense_layers) {
      if (!l.feed_forward_width || l.feed_forward_width > 32768 ||
          l.feed_forward_width % 256 ||
          !BindFfnProjections(p, l, E, {2, 3, 6, 7, 8, 12, 13, 14, 20, 23, 41},
                              dense))
        return Fail(error, "unsupported Flint leading dense matrices");
    } else {
      const auto F = e.feed_forward_width, X = e.expert_count,
                 S = e.shared_feed_forward_width;
      if (l.feed_forward_width != F ||
          !p.Tensor(l.tensors, "expert_router", E, X, {0, 30}, i, 2) ||
          !p.TensorShape(l.tensors, "expert_gate", {E, F, X}, {12, 13, 14, 8},
                         i) ||
          !p.TensorShape(l.tensors, "expert_up", {E, F, X}, {12, 13, 14, 8},
                         i) ||
          !p.TensorShape(l.tensors, "expert_down", {F, E, X},
                         {12, 13, 14, 8, 6}, i))
        return false;
      const auto &g = *Role(l.tensors, "expert_gate"),
                 &u = *Role(l.tensors, "expert_up"),
                 &d = *Role(l.tensors, "expert_down");
      const auto &r = *Role(l.tensors, "expert_router");
      AppendExpertRow(experts,
                      {E, F, X, g.storage_type, u.storage_type, d.storage_type,
                       g.byte_size, u.byte_size, d.byte_size});
      AppendRouterRow(routers,
                      {E, X, e.experts_per_token, r.storage_type, r.byte_size});
      CanonicalProjectionFacts gsh, ush, dsh;
      if (!p.CanonicalProjection(l.tensors, "shared_gate", E, S, i, &gsh) ||
          !p.CanonicalProjection(l.tensors, "shared_up", E, S, i, &ush) ||
          !p.CanonicalProjection(l.tensors, "shared_down", S, E, i, &dsh))
        return false;
      if (!BuildFfnConfig(p,
                          {E, S, gsh.storage_tag, ush.storage_tag,
                           dsh.storage_tag, gsh.weight_bytes, ush.weight_bytes,
                           dsh.weight_bytes},
                          shared))
        return false;
      p.Projection(r, E, X);
    }
  }
  // Reuse the existing ordinary loop/epoch/head ABI, with Flint attention/FFN.
  if (!EmitOrdinaryDecoderBaseFacts(p, m, s, "qwen3", Q, KV, embedding,
                                    attention))
    return false;
  p.Index("qwen3.model.output_tag", output.storage_tag);
  p.Index("qwen3.model.tie_word_embeddings", m.output_tied_to_embedding);
  p.Index("flint.model.leading_dense_layers", e.leading_dense_layers);
  p.Index("flint.model.expert_count", e.expert_count);
  p.Index("flint.model.expert_width", e.feed_forward_width);
  p.Index("flint.model.experts_per_token", e.experts_per_token);
  p.Lookup("loomify.config.layer_flint_attention", schedules);
  p.Lookup("loomify.config.flint_dense_ffn", dense);
  p.Lookup("loomify.config.flint_experts", experts);
  p.Lookup("loomify.config.flint_shared_ffn", shared);
  p.Lookup("loomify.config.flint_router", routers);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
