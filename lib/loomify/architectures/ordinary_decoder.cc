// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/rotary_frequencies.h"

namespace hrx::loomify_gguf::internal {
bool ValidateTextOnlyVisionFacts(const model::ModelDescriptor &m,
                                 bool interleaved, std::string *error) {
  if (!m.vision_language ||
      m.vision_language->interleaved_rope != interleaved ||
      m.vision_language->deepstack_layers > m.layers.size() ||
      (!interleaved && m.vision_language->deepstack_layers))
    return Fail(error, "unsupported text-only VL source profile");
  uint64_t total = 0;
  for (const auto section : m.vision_language->rope_sections) {
    if (section > 64)
      return Fail(error, "invalid text-only M-RoPE section extent");
    total += section;
  }
  if (total != 64 || m.key_head_width != 128 || m.value_head_width != 128 ||
      m.rope.width != 128)
    return Fail(error, "unsupported text-only M-RoPE head/section geometry");
  return true;
}
bool BindCanonicalAttentionMatrices(
    Producer &p, const model::LayerDescriptor &layer, uint64_t hidden,
    const AttentionSizes &sizes, ConfigRows &rows,
    std::initializer_list<uint32_t> formats, const char *encoding_error) {
  const char *roles[] = {"query", "key", "value", "attention_output"};
  const uint64_t inputs[] = {hidden, hidden, hidden, sizes.output_input_width};
  const uint64_t outputs[] = {sizes.query_width, sizes.key_width,
                              sizes.value_width, hidden};
  CanonicalProjectionFacts operands[4];
  for (size_t i = 0; i < 4; ++i) {
    if (formats.size()) {
      const auto *tensor = Role(layer.tensors, roles[i]);
      if (!tensor || std::find(formats.begin(), formats.end(),
                               tensor->storage_type) == formats.end())
        return Fail(p.error, encoding_error);
    }
    if (!p.CanonicalProjection(layer.tensors, roles[i], inputs[i], outputs[i],
                               layer.index, &operands[i]))
      return false;
  }
  AppendAttentionRow(rows,
                     {hidden, sizes.query_width, sizes.key_width,
                      sizes.value_width, sizes.output_input_width,
                      operands[0].storage_tag, operands[1].storage_tag,
                      operands[2].storage_tag, operands[3].storage_tag,
                      operands[0].weight_bytes, operands[1].weight_bytes,
                      operands[2].weight_bytes, operands[3].weight_bytes});
  return true;
}
bool BindOrdinaryAttentionMatrices(Producer &p, const model::LayerDescriptor &l,
                                   uint64_t E, uint64_t Q, uint64_t KV,
                                   ConfigRows &attention,
                                   std::initializer_list<uint32_t> formats) {
  if (!p.Tensor(l.tensors, "query", E, Q, formats, l.index) ||
      !p.Tensor(l.tensors, "key", E, KV, formats, l.index) ||
      !p.Tensor(l.tensors, "value", E, KV, formats, l.index) ||
      !p.Tensor(l.tensors, "attention_output", Q, E, formats, l.index))
    return false;
  const auto &q = *Role(l.tensors, "query"), &k = *Role(l.tensors, "key"),
             &v = *Role(l.tensors, "value"),
             &o = *Role(l.tensors, "attention_output");
  for (const auto &projection :
       std::vector<std::tuple<const model::TensorRecord *, uint64_t, uint64_t>>{
           {&q, E, Q}, {&k, E, KV}, {&v, E, KV}, {&o, Q, E}}) {
    CanonicalProjectionFacts checked;
    if (!CheckCanonicalProjection(*std::get<0>(projection),
                                  std::get<1>(projection),
                                  std::get<2>(projection), &checked, p.error))
      return false;
  }
  const AttentionValues values{E,
                               Q,
                               KV,
                               KV,
                               Q,
                               q.storage_type,
                               k.storage_type,
                               v.storage_type,
                               o.storage_type,
                               q.byte_size,
                               k.byte_size,
                               v.byte_size,
                               o.byte_size};
  return BuildAttentionConfig(p, values, attention);
}
bool BindOrdinaryDecoderMatrices(Producer &p, const model::LayerDescriptor &l,
                                 uint64_t E, uint64_t Q, uint64_t KV,
                                 ConfigRows &attention, ConfigRows &ffn) {
  return BindOrdinaryAttentionMatrices(p, l, E, Q, KV, attention) &&
         BindFfnProjections(p, l, E, {2, 3, 12, 14, 41}, ffn);
}
bool EmitOrdinaryDecoderBaseFacts(Producer &p, const model::ModelDescriptor &m,
                                  const ConfigurationSettings &s,
                                  std::string_view family_prefix, uint64_t Q,
                                  uint64_t KV,
                                  const OrdinaryEmbeddingFacts &embedding,
                                  const ConfigRows &attention) {
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  const auto QH = m.layers.front().query_heads, KH = m.layers.front().kv_heads;
  const auto prefix = std::string(family_prefix) + ".";
  OrdinaryLayout layout;
  if (!ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &layout,
                             p.error))
    return false;
  const auto history = layout.history_capacity;
  p.Index(prefix + "model.hidden_size", E);
  p.Index(prefix + "model.query_size", Q);
  p.Index(prefix + "model.kv_size", KV);
  p.Index(prefix + "model.vocabulary_size", V);
  p.Index(prefix + "model.layer_count", m.layers.size());
  p.Index(prefix + "model.query_heads", QH);
  p.Index(prefix + "model.kv_heads", KH);
  p.Index(prefix + "model.head_size", H);
  p.Index(prefix + "model.history_capacity", history);
  p.Real(prefix + "model.rms_epsilon", float(m.rms_epsilon));
  p.Real(prefix + "model.rope_log_step",
         float(-2 * std::log(m.rope.base) / m.rope.width));
  // Data follows actual ordinary rotary facts; other policies keep device math.
  if (H == 128 && m.rope.width == H && m.rope.scaling_kind != "yarn")
    p.text << EmitOrdinaryRotaryFrequencies(
        H, float(-2 * std::log(m.rope.base) / m.rope.width));
  // Dense and routed Qwen3 share the same attention command provider. Keep its
  // rotary facts together so an unchanged routed consumer has an explicit plain
  // selection as well; other families retain their own RoPE interfaces.
  if (family_prefix == "qwen3") {
    const bool yarn = m.rope.scaling_kind == "yarn";
    p.Index(prefix + "model.rope_yarn", yarn);
    p.Real(prefix + "model.rope_factor",
           yarn ? float(m.rope.scaling_factor) : 1);
    p.Real(prefix + "model.rope_correction_low", yarn ? m.rope.yarn_low : 0);
    p.Real(prefix + "model.rope_correction_high", yarn ? m.rope.yarn_high : 0);
    p.Real(prefix + "model.rope_amplitude", yarn ? m.rope.yarn_amplitude : 1);
  }
  p.Real(prefix + "model.attention_scale", float(1 / std::sqrt(double(H))));
  p.Index(prefix + "model.embedding_tag", embedding.storage_tag);
  p.Index(prefix + "model.embedding_weight_bytes", embedding.weight_bytes);
  p.Index(prefix + "model.output_weight_bytes",
          Role(m.globals, "output")->byte_size);
  p.Index("runner." + std::string(family_prefix) + ".prefill_token_count",
          s.token_capacity);
  p.Index(prefix + "attention.cache_capacity", s.context_capacity);
  p.Index(prefix + "attention.pool_capacity", layout.pool_capacity);
  p.Index(prefix + "attention.cache_base", layout.cache_base, "offset");
  p.Index(prefix + "attention.map_origin", 2048, "offset");
  p.Index("qwen38.greedy_argmax.output_capacity", V);
  p.OrdinaryPreparation(E, m.layers.size(), KV, history, s.token_capacity,
                        s.context_capacity, layout.pool_capacity,
                        layout.cache_base, 2048);
  p.ProjectionCapacities();
  p.Lookup("loomify.config.layer_attention", attention);
  return true;
}
bool EmitOrdinaryDecoderFacts(Producer &p, const model::ModelDescriptor &m,
                              const ConfigurationSettings &s,
                              std::string_view family_prefix, uint64_t Q,
                              uint64_t KV,
                              const OrdinaryEmbeddingFacts &embedding,
                              const ConfigRows &attention,
                              const ConfigRows &ffn) {
  if (!EmitOrdinaryDecoderBaseFacts(p, m, s, family_prefix, Q, KV, embedding,
                                    attention))
    return false;
  p.Lookup("loomify.config.layer_ffn", ffn);
  return true;
}
} // namespace hrx::loomify_gguf::internal
