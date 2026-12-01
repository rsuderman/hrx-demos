// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/assembly_registry.h"

namespace hrx::loomify_gguf::internal {
namespace {
// Initial bounded consumer class. This admits numerical facts, never a model
// name or file identity. Other Qwen3 products retain their original row route.
bool ShapeExecutionProfile(const model::ModelDescriptor &m) {
  if (m.embedding_width != 1024 || m.vocabulary_size != 151936 ||
      m.layers.size() != 28 || m.key_head_width != 128 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear") ||
      m.rope.scaling_factor != 1 || !m.output_tied_to_embedding ||
      Role(m.globals, "token_embedding")->storage_type != 14 ||
      Role(m.globals, "output")->storage_type != 14)
    return false;
  constexpr uint32_t value_and_down[] = {14, 14, 14, 12, 12, 14, 12, 12, 14, 12,
                                         12, 14, 12, 12, 14, 12, 12, 14, 12, 12,
                                         14, 12, 12, 14, 14, 14, 14, 14};
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &layer = m.layers[i];
    if (layer.query_heads != 16 || layer.kv_heads != 8 ||
        layer.feed_forward_width != 3072)
      return false;
    for (const char *role :
         {"query", "key", "attention_output", "ffn_gate", "ffn_up"})
      if (Role(layer.tensors, role)->storage_type != 12)
        return false;
    for (const char *role : {"value", "ffn_down"})
      if (Role(layer.tensors, role)->storage_type != value_and_down[i])
        return false;
  }
  return true;
}
} // namespace
bool EmitQwen3Ordinary(const model::ModelDescriptor &m,
                       const std::string &asset, const ConfigurationSettings &s,
                       ConfigurationFacts *out, std::string *error,
                       std::string_view source_family) {
  if (!out || asset.empty())
    return Fail(error,
                "configuration requires output and source asset identity");
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  const bool yarn = m.rope.scaling_kind == "yarn";
  if (m.family != source_family || m.layers.empty() || m.layers.size() > 64 ||
      !E || E > 32768 || E % 256 || !V || V > 262144 || H != 128 ||
      m.value_head_width != H || m.ssm || m.rope.width != H ||
      (!yarn && m.rope.scaling_factor != 1) ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear" &&
       !yarn) ||
      !PositiveF32(m.rms_epsilon) || !PositiveF32(m.rope.base) ||
      m.rope.base < 1)
    return Fail(error, "unsupported Qwen3 geometry, rotary or output binding");
  if (yarn &&
      (!PositiveF32(m.rope.scaling_factor) || m.rope.base <= 1 ||
       !m.rope.original_context || !PositiveF32(m.rope.yarn_amplitude) ||
       !std::isfinite(m.rope.yarn_low) || !std::isfinite(m.rope.yarn_high) ||
       m.rope.yarn_low < 0 || m.rope.yarn_low > m.rope.yarn_high ||
       m.rope.yarn_high > H - 1))
    return Fail(error, "unsupported Qwen3 resolved YaRN facts");
  const auto QH = m.layers.front().query_heads, KH = m.layers.front().kv_heads;
  AttentionSizes sizes;
  if (!QH || QH > 128 || !KH || KH > QH || QH % KH ||
      !ComputeAttentionSizes(QH, KH, H, H, &sizes, nullptr) ||
      sizes.query_width > 32768)
    return Fail(error, "unsupported Qwen3 attention head geometry");
  const auto Q = sizes.query_width, KV = sizes.key_width;
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.Tensor(m.globals, "output", E, V, {14, 41}) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return false;
  p.Projection(*Role(m.globals, "output"), E, V);
  ConfigRows ffn, attention;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto F = l.feed_forward_width;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != QH || l.kv_heads != KH || !F || F > 32768 || F % 256 ||
        l.attention_window || l.rope_base != m.rope.base)
      return Fail(error, "unsupported Qwen3 layer identity or geometry");
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, l.index) ||
        !BindQkNorms(p, l, H, H))
      return false;
    if (!BindOrdinaryDecoderMatrices(p, l, E, Q, KV, attention, ffn))
      return false;
  }
  if (!EmitOrdinaryDecoderFacts(p, m, s, "qwen3", Q, KV, embedding, attention,
                                ffn))
    return false;
  p.Index("qwen3.model.output_tag", Role(m.globals, "output")->storage_type);
  p.Index("qwen3.model.tie_word_embeddings", m.output_tied_to_embedding);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
bool EmitQwen3(const model::ModelDescriptor &m, const std::string &asset,
               const ConfigurationSettings &s, ConfigurationFacts *out,
               std::string *error) {
  if (!EmitQwen3Ordinary(m, asset, s, out, error, "qwen3"))
    return false;
  out->source += std::string("config.def @qwen3.model.specialized_shapes = ") +
                 (ShapeExecutionProfile(m) ? "1" : "0") + " : index\n";
  return true;
}
} // namespace hrx::loomify_gguf::internal
