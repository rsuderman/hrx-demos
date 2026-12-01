// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitMellum(const model::ModelDescriptor &m, const std::string &asset,
                const ConfigurationSettings &s, ConfigurationFacts *out,
                std::string *error) {
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  if (!out || asset.empty() || m.family != "mellum" || m.layers.empty() ||
      m.layers.size() > 64 || E != 2304 || !V || V > 262144 || H != 128 ||
      m.value_head_width != H || m.rope.width != H ||
      m.output_tied_to_embedding || m.ssm || m.short_convolution ||
      !m.routed_experts || m.routed_experts->expert_count != 64 ||
      m.routed_experts->experts_per_token != 8 ||
      m.routed_experts->feed_forward_width != 896 ||
      m.routed_experts->shared_feed_forward_width ||
      m.rope.scaling_kind != "yarn" || !PositiveF32(m.rope.scaling_factor) ||
      !PositiveF32(m.rope.yarn_amplitude) || !PositiveF32(m.rope.base) ||
      m.rope.base <= 1 || !PositiveF32(m.rms_epsilon) ||
      s.context_capacity > 131072)
    return Fail(error, "unsupported Mellum geometry, rotary or expert profile");
  if (!m.rope.original_context || !std::isfinite(m.rope.yarn_low) ||
      !std::isfinite(m.rope.yarn_high) || m.rope.yarn_low < 0 ||
      m.rope.yarn_low > m.rope.yarn_high || m.rope.yarn_high > H - 1)
    return Fail(error, "unsupported Mellum resolved YaRN facts");
  constexpr uint64_t QH = 32, KH = 4, Q = 4096, KV = 512, F = 896, X = 64;
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      embedding.storage_tag != 8 ||
      !p.CanonicalProjection(m.globals, "output", E, V, std::nullopt,
                             &output) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return Fail(error, "unsupported Mellum root tensors");
  p.Projection(*Role(m.globals, "output"), E, V);
  ConfigRows attention, experts, windows;
  double local_base = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != QH || l.kv_heads != KH ||
        (l.rope_width && l.rope_width != H) || !PositiveF32(l.rope_base) ||
        l.rope_base <= 1 || (l.attention_window && l.attention_window != 1024))
      return Fail(error, "unsupported Mellum layer or window geometry");
    if (l.attention_window) {
      if (local_base && local_base != l.rope_base)
        return Fail(error, "inconsistent Mellum local rotary base");
      local_base = l.rope_base;
    } else if (l.rope_base != m.rope.base)
      return Fail(error, "inconsistent Mellum global rotary base");
    for (const char *role : {"query", "key", "value", "attention_output"}) {
      const auto *tensor = Role(l.tensors, role);
      if (!tensor || tensor->storage_type != 8)
        return Fail(error, "Mellum attention requires Q8_0 projections");
    }
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "query_norm", H, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "key_norm", H, 1, {0}, l.index) ||
        !BindOrdinaryAttentionMatrices(p, l, E, Q, KV, attention) ||
        !p.Tensor(l.tensors, "expert_router", E, X, {0}, l.index, 2) ||
        !p.TensorShape(l.tensors, "expert_gate", {E, F, X}, {12, 13, 14, 8},
                       l.index) ||
        !p.TensorShape(l.tensors, "expert_up", {E, F, X}, {12, 13, 14, 8},
                       l.index) ||
        !p.TensorShape(l.tensors, "expert_down", {F, E, X}, {6, 8}, l.index))
      return false;
    const auto &g = *Role(l.tensors, "expert_gate"),
               &u = *Role(l.tensors, "expert_up"),
               &d = *Role(l.tensors, "expert_down");
    AppendExpertRow(experts,
                    {E, F, X, g.storage_type, u.storage_type, d.storage_type,
                     g.byte_size, u.byte_size, d.byte_size});
    windows.push_back({l.attention_window, l.attention_window ? 1u : 0u});
  }
  if (!EmitOrdinaryDecoderBaseFacts(p, m, s, "mellum", Q, KV, embedding,
                                    attention))
    return false;
  p.Index("mellum.model.output_tag", output.storage_tag);
  p.Index("mellum.model.tie_word_embeddings", 0);
  p.Real("mellum.model.rope_log_step_local",
         float(-2 * std::log(local_base ? local_base : m.rope.base) / H));
  p.Real("mellum.model.rope_factor", float(m.rope.scaling_factor));
  p.Real("mellum.model.rope_correction_low", m.rope.yarn_low);
  p.Real("mellum.model.rope_correction_high", m.rope.yarn_high);
  p.Real("mellum.model.rope_amplitude", m.rope.yarn_amplitude);
  p.Lookup("loomify.config.layer_experts", experts);
  p.Lookup("loomify.config.layer_window", windows);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
