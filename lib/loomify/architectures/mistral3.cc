// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitMistral3(const model::ModelDescriptor &m, const std::string &asset,
                  const ConfigurationSettings &s, ConfigurationFacts *out,
                  std::string *error) {
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  if (m.family != "mistral3" || m.layers.size() != 26 || E != 3072 ||
      V != 131072 || H != 128 || m.value_head_width != 128 || m.ssm ||
      m.routed_experts || m.rope.width != 128 || m.rope.base != 1000000 ||
      m.rope.scaling_kind != "yarn" || m.rope.scaling_factor != 16 ||
      m.rope.original_context != 16384 || m.rope.yarn_beta_fast != 32 ||
      m.rope.yarn_beta_slow != 1 || m.rope.yarn_amplitude != 1 ||
      !std::isfinite(m.rope.yarn_low) || !std::isfinite(m.rope.yarn_high) ||
      m.rope.yarn_low < 0 || m.rope.yarn_low > m.rope.yarn_high ||
      m.rope.yarn_high > 127 || float(m.attention_temperature_scale) != 0.1f ||
      !PositiveF32(m.rms_epsilon))
    return Fail(error,
                "unsupported Ministral3 geometry or YaRN/temperature policy");
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.Tensor(m.globals, "output", E, V, {14}) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return false;
  if (embedding.storage_tag != 14)
    return Fail(error, "unsupported Ministral3 embedding encoding");
  p.Projection(*Role(m.globals, "output"), E, V);
  ConfigRows attention, ffn;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != 32 || l.kv_heads != 8 ||
        l.feed_forward_width != 9216 || l.attention_window ||
        l.rope_base != m.rope.base)
      return Fail(error, "unsupported Ministral3 layer identity or geometry");
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, l.index) ||
        !BindOrdinaryDecoderMatrices(p, l, E, 4096, 1024, attention, ffn))
      return false;
  }
  if (!EmitOrdinaryDecoderFacts(p, m, s, "mistral3", 4096, 1024, embedding,
                                attention, ffn))
    return false;
  p.Index("mistral3.model.output_tag", Role(m.globals, "output")->storage_type);
  p.Index("mistral3.model.tie_word_embeddings", m.output_tied_to_embedding);
  p.Real("mistral3.model.rope_factor", m.rope.scaling_factor);
  p.Real("mistral3.model.rope_correction_low", m.rope.yarn_low);
  p.Real("mistral3.model.rope_correction_high", m.rope.yarn_high);
  p.Real("mistral3.model.rope_amplitude", m.rope.yarn_amplitude);
  p.Real("mistral3.model.temperature_scale",
         float(m.attention_temperature_scale));
  p.Index("mistral3.model.temperature_original_context",
          m.rope.original_context);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
