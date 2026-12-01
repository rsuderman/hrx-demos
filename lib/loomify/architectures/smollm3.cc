// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/assembly_registry.h"

namespace hrx::loomify_gguf::internal {
bool EmitSmolLm3(const model::ModelDescriptor &m, const std::string &asset,
                 const ConfigurationSettings &s, ConfigurationFacts *out,
                 std::string *error) {
  if (!out || asset.empty())
    return Fail(error,
                "configuration requires output and source asset identity");
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  if (m.family != "smollm3" || m.layers.empty() || m.layers.size() > 64 || !E ||
      E > 32768 || E % 256 || !V || V > 262144 || H != 128 ||
      m.value_head_width != H || m.ssm || !m.output_tied_to_embedding ||
      m.rope.width != H || m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear") ||
      !PositiveF32(m.rms_epsilon) || !PositiveF32(m.rope.base) ||
      m.rope.base < 1)
    return Fail(error,
                "unsupported SmolLM3 geometry, rotary or output binding");
  const auto QH = m.layers.front().query_heads, KH = m.layers.front().kv_heads;
  AttentionSizes sizes;
  if (!QH || QH > 128 || !KH || KH > QH || QH % KH ||
      !ComputeAttentionSizes(QH, KH, H, H, &sizes, nullptr) ||
      sizes.query_width > 32768)
    return Fail(error, "unsupported SmolLM3 attention head geometry");
  const auto Q = sizes.query_width, KV = sizes.key_width;
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.Tensor(m.globals, "output", E, V, {14}) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return false;
  p.Projection(*Role(m.globals, "output"), E, V);
  ConfigRows attention, ffn;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto F = l.feed_forward_width;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != QH || l.kv_heads != KH || !F || F > 32768 || F % 256 ||
        l.attention_window || l.rope_base != m.rope.base)
      return Fail(error, "unsupported SmolLM3 layer identity or geometry");
    for (const auto &binding : l.tensors)
      if (binding.role == "query_norm" || binding.role == "key_norm" ||
          binding.role == "query_bias" || binding.role == "key_bias" ||
          binding.role == "value_bias")
        return Fail(
            error,
            "SmolLM3 does not use attention bias or Q/K head normalization");
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, l.index) ||
        !BindOrdinaryAttentionMatrices(p, l, E, Q, KV, attention,
                                       {2, 3, 6, 8, 12, 13, 14, 23}) ||
        !BindFfnProjections(p, l, E, {2, 3, 12, 13, 14}, ffn))
      return false;
  }
  if (!EmitOrdinaryDecoderFacts(p, m, s, "smollm3", Q, KV, embedding, attention,
                                ffn))
    return false;
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
