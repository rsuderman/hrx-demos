// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitGptOss(const model::ModelDescriptor &m, const std::string &asset,
                const ConfigurationSettings &s, ConfigurationFacts *out,
                std::string *error) {
  if (!out || asset.empty())
    return Fail(error,
                "configuration requires output and source asset identity");
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  if (m.family != "gpt-oss" || m.layers.empty() || m.layers.size() > 64 ||
      E != 2880 || !V || V > 262144 || H != 64 || m.value_head_width != H ||
      m.rope.width != H || m.rope.scaling_kind != "yarn" ||
      !PositiveF32(m.rope.base) || m.rope.base <= 1 ||
      !PositiveF32(m.rope.scaling_factor) ||
      !PositiveF32(m.rope.yarn_amplitude) || !std::isfinite(m.rope.yarn_low) ||
      !std::isfinite(m.rope.yarn_high) || m.rope.yarn_low < 0 ||
      m.rope.yarn_low > m.rope.yarn_high || m.rope.yarn_high > H - 1 ||
      !PositiveF32(m.rms_epsilon) || m.ssm || m.short_convolution ||
      !m.routed_experts || m.routed_experts->expert_count != 32 ||
      m.routed_experts->experts_per_token != 4 ||
      m.routed_experts->feed_forward_width != 2880 ||
      m.routed_experts->shared_expert_count ||
      m.routed_experts->shared_feed_forward_width ||
      m.routed_experts->leading_dense_layers)
    return Fail(error,
                "unsupported GPT-OSS geometry, rotary or expert profile");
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
  p.Projection(*Role(m.globals, "output"), E, V);
  ConfigRows attention, windows;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.attention_ordinal != i || l.query_heads != 64 || l.kv_heads != 8 ||
        l.feed_forward_width != 2880 ||
        l.attention_window != (i % 2 ? 0 : 128) || !l.rope_enabled ||
        l.rope_base != m.rope.base || l.rope_width != H)
      return Fail(error, "unsupported GPT-OSS layer identity or geometry");
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, l.index) ||
        !BindOrdinaryAttentionMatrices(p, l, E, 4096, 512, attention) ||
        !p.Tensor(l.tensors, "query_bias", 4096, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "key_bias", 512, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "value_bias", 512, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "attention_output_bias", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "attention_sink", 64, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "expert_router", E, 32, {0}, l.index, 2) ||
        !p.Tensor(l.tensors, "expert_router_bias", 32, 1, {0}, l.index))
      return false;
    for (const auto *role : {"expert_gate", "expert_up", "expert_down"})
      if (!p.TensorShape(l.tensors, role, {2880, 2880, 32}, {39}, l.index))
        return false;
    for (const auto *role :
         {"expert_gate_bias", "expert_up_bias", "expert_down_bias"})
      if (!p.TensorShape(l.tensors, role, {2880, 32}, {0}, l.index))
        return false;
    windows.push_back({l.attention_window});
  }
  EmitOrdinaryDecoderBaseFacts(p, m, s, "qwen3", 4096, 512, embedding,
                               attention);
  p.Index("qwen3.model.output_tag", output.storage_tag);
  p.Index("qwen3.model.tie_word_embeddings", m.output_tied_to_embedding);
  p.Lookup("loomify.config.layer_gptoss_attention", windows);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
