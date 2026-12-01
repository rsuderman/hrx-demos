// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitLaguna(const model::ModelDescriptor &m, const std::string &asset,
                const ConfigurationSettings &s, ConfigurationFacts *out,
                std::string *error) {
  if (!out || asset.empty() || m.family != "laguna" ||
      m.embedding_width != 2048 || !m.vocabulary_size ||
      m.vocabulary_size > 262144 || m.layers.size() < 2 ||
      m.layers.size() > 64 || m.key_head_width != 128 ||
      m.value_head_width != 128 || m.rope.width != 64 ||
      m.rope.scaling_kind != "yarn" || !PositiveF32(m.rope.base) ||
      m.rope.base <= 1 || !PositiveF32(m.rope.scaling_factor) ||
      !m.rope.original_context || !PositiveF32(m.rope.yarn_amplitude) ||
      !std::isfinite(m.rope.yarn_low) || !std::isfinite(m.rope.yarn_high) ||
      m.rope.yarn_low < 0 || m.rope.yarn_low > m.rope.yarn_high ||
      m.rope.yarn_high > m.rope.width - 1 || !PositiveF32(m.rms_epsilon) ||
      m.ssm || m.short_convolution || m.output_tied_to_embedding ||
      !m.routed_experts || m.routed_experts->expert_count != 256 ||
      m.routed_experts->experts_per_token != 8 ||
      m.routed_experts->feed_forward_width != 512 ||
      m.routed_experts->shared_feed_forward_width != 512 ||
      m.routed_experts->leading_dense_layers != 1)
    return Fail(error,
                "unsupported Laguna geometry, rotary or routing profile");
  constexpr uint64_t E = 2048, H = 128, KV = 1024, F = 512, X = 256;
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, m.vocabulary_size,
                           &embedding) ||
      embedding.storage_tag != 12 ||
      !p.Tensor(m.globals, "output", E, m.vocabulary_size, {14}) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return Fail(error, "unsupported Laguna root tensors");
  p.Projection(*Role(m.globals, "output"), E, m.vocabulary_size);
  ConfigRows attention, gates, info, ffn, experts, shared;
  double local_base = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool local = i % 4 != 0;
    const uint64_t QH = local ? 64u : 48u, Q = QH * H;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != QH || l.kv_heads != 8 ||
        l.rope_width != (local ? 128u : 64u) || l.feed_forward_width != 8192 ||
        l.attention_window != (local ? 512u : 0u) ||
        !PositiveF32(l.rope_base) || l.rope_base <= 1 ||
        (!local && l.rope_base != m.rope.base) || l.recurrent_ordinal ||
        l.convolution_ordinal)
      return Fail(error, "unsupported Laguna layer schedule or rotary profile");
    if (local) {
      if (local_base && local_base != l.rope_base)
        return Fail(error, "inconsistent Laguna local base");
      local_base = l.rope_base;
    }
    for (const char *role : {"query", "key", "value", "attention_output"}) {
      const auto *t = Role(l.tensors, role);
      if (!t || t->storage_type !=
                    (std::string_view(role) == "attention_output" ? 14u : 8u))
        return Fail(error, "unsupported Laguna attention projection encoding");
    }
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, i) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, i) ||
        !p.Tensor(l.tensors, "query_norm", H, 1, {0}, i) ||
        !p.Tensor(l.tensors, "key_norm", H, 1, {0}, i) ||
        !BindOrdinaryAttentionMatrices(p, l, E, Q, KV, attention))
      return false;
    CanonicalProjectionFacts gate;
    if (!p.CanonicalProjection(l.tensors, "attention_gate", E, QH, i, &gate) ||
        gate.storage_tag != 8)
      return Fail(error, "unsupported Laguna head gate");
    gates.push_back({gate.storage_tag, gate.weight_bytes});
    info.push_back({QH, Q, l.attention_window, local ? 1u : 0u});
    if (!i) {
      if (!p.Tensor(l.tensors, "ffn_gate", E, 8192, {12}, i) ||
          !p.Tensor(l.tensors, "ffn_up", E, 8192, {12}, i) ||
          !p.Tensor(l.tensors, "ffn_down", 8192, E, {12}, i))
        return false;
      if (!BuildFfnFormatsConfig(p,
                                 {E, 8192, 12, 12, 12,
                                  Role(l.tensors, "ffn_gate")->byte_size,
                                  Role(l.tensors, "ffn_up")->byte_size,
                                  Role(l.tensors, "ffn_down")->byte_size},
                                 ffn))
        return false;
      experts.push_back(std::vector<uint64_t>(6, 0));
      shared.push_back(std::vector<uint64_t>(6, 0));
      continue;
    }
    if (!p.Tensor(l.tensors, "expert_router", E, X, {0}, i, 2) ||
        !p.Tensor(l.tensors, "expert_bias", X, 1, {0}, i) ||
        !p.TensorShape(l.tensors, "expert_gate", {E, F, X}, {12}, i) ||
        !p.TensorShape(l.tensors, "expert_up", {E, F, X}, {12}, i) ||
        !p.TensorShape(l.tensors, "expert_down", {F, E, X}, {12}, i))
      return false;
    CanonicalProjectionFacts g, u, d;
    if (!p.CanonicalProjection(l.tensors, "shared_gate", E, F, i, &g) ||
        !p.CanonicalProjection(l.tensors, "shared_up", E, F, i, &u) ||
        !p.CanonicalProjection(l.tensors, "shared_down", F, E, i, &d) ||
        g.storage_tag != 8 || u.storage_tag != 8 || d.storage_tag != 8)
      return Fail(error, "unsupported Laguna always-on shared expert");
    ffn.push_back(std::vector<uint64_t>(6, 0));
    AppendExpertRow(experts, {E, F, X, 12, 12, 12,
                              Role(l.tensors, "expert_gate")->byte_size,
                              Role(l.tensors, "expert_up")->byte_size,
                              Role(l.tensors, "expert_down")->byte_size});
    if (!BuildFfnFormatsConfig(p,
                               {E, F, g.storage_tag, u.storage_tag,
                                d.storage_tag, g.weight_bytes, u.weight_bytes,
                                d.weight_bytes},
                               shared))
      return false;
  }
  if (!EmitOrdinaryDecoderBaseFacts(p, m, s, "laguna", 6144, KV, embedding,
                                    attention))
    return false;
  p.Index("laguna.model.output_tag", 14);
  p.Index("laguna.model.tie_word_embeddings", 0);
  p.Real("laguna.model.rope_log_step_local",
         float(-2 * std::log(local_base) / 128));
  p.Real("laguna.model.rope_factor", float(m.rope.scaling_factor));
  p.Real("laguna.model.rope_correction_low", m.rope.yarn_low);
  p.Real("laguna.model.rope_correction_high", m.rope.yarn_high);
  p.Real("laguna.model.rope_amplitude", m.rope.yarn_amplitude);
  p.Lookup("loomify.config.layer_info", info);
  p.Lookup("loomify.config.layer_attention_gate", gates);
  p.Lookup("loomify.config.layer_ffn", ffn);
  p.Lookup("loomify.config.layer_experts", experts);
  p.Lookup("loomify.config.layer_shared_ffn", shared);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
