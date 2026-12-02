// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
namespace hrx::model::internal {
namespace {
std::vector<bool> Recurrent(const Loader &l, size_t count) {
  const std::string key = "attention.recurrent_layers";
  const auto *f = l.Field(key);
  if (!f) {
    const auto interval = l.Int("full_attention_interval", 4);
    std::vector<bool> out;
    for (size_t i = 0; i < count; ++i)
      out.push_back((i + 1) % interval != 0);
    return out;
  }
  auto value = [&](const MetadataScalar &v) {
    if (auto b = std::get_if<bool>(&v))
      return *b;
    auto n = l.Integer(v, key, false);
    if (n > 1)
      l.Fail("expected boolean recurrent map: " + l.prefix + key);
    return n != 0;
  };
  if (f->source_type != 9)
    return std::vector<bool>(count, value(f->scalar));
  if (f->elements_omitted || f->elements.size() != count ||
      f->element_count != count)
    l.Fail("wrong recurrent array length: " + l.prefix + key);
  std::vector<bool> out;
  for (const auto &v : f->elements)
    out.push_back(value(v));
  return out;
}
} // namespace
const char *PaddedTensorSuffix(std::string_view role, bool layer) {
  if (!layer) {
    if (role == "rope_frequencies")
      return "rope_freqs.weight";
    if (role == "layer_input_projection")
      return "per_layer_model_proj.weight";
    if (role == "layer_input_embedding")
      return "per_layer_token_embd.weight";
    if (role == "layer_input_norm")
      return "per_layer_proj_norm.weight";
    return nullptr;
  }
  if (role == "layer_input_gate")
    return "inp_gate.weight";
  if (role == "layer_input_output")
    return "proj.weight";
  if (role == "layer_input_post_norm")
    return "post_norm.weight";
  if (role == "layer_output_scale")
    return "layer_output_scale.weight";
  if (role == "expert_router_scale")
    return "ffn_gate_inp.scale";
  if (role == "expert_gate_up")
    return "ffn_gate_up_exps.weight";
  if (role == "expert_down")
    return "ffn_down_exps.weight";
  if (role == "expert_down_scale")
    return "ffn_down_exps.scale";
  if (role == "expert_input_norm")
    return "pre_ffw_norm_2.weight";
  if (role == "dense_branch_norm")
    return "post_ffw_norm_1.weight";
  if (role == "expert_branch_norm")
    return "post_ffw_norm_2.weight";
  return nullptr;
}
const char *GatedDeltaTensorSuffix(std::string_view role, bool is_layer) {
  if (!is_layer)
    return nullptr;

  if (role == "recurrent_qkv")
    return "attn_qkv.weight";
  if (role == "recurrent_gate")
    return "attn_gate.weight";
  if (role == "convolution")
    return "ssm_conv1d.weight";
  if (role == "dt_bias")
    return "ssm_dt.bias";
  if (role == "decay")
    return "ssm_a";
  if (role == "beta")
    return "ssm_beta.weight";
  if (role == "alpha")
    return "ssm_alpha.weight";
  if (role == "recurrent_norm")
    return "ssm_norm.weight";
  if (role == "recurrent_output")
    return "ssm_out.weight";
  return nullptr;
}
void ReadPaddedDecoderFacts(const Loader &l, ModelDescriptor &m) {
  m.shared_kv_layers = l.Int("attention.shared_kv_layers", 0, false);
  m.layer_input_width = l.Int("embedding_length_per_layer_input", 0, false);
  if (m.shared_kv_layers >= m.layers.size() ||
      (m.shared_kv_layers && !m.layer_input_width))
    l.Fail("invalid Gemma4 shared-KV/layer-input facts");
  const auto *pattern = l.Field("attention.sliding_window_pattern");
  if (!pattern || pattern->source_type != 9 || pattern->element_type != 7 ||
      pattern->elements_omitted || pattern->element_count != m.layers.size() ||
      pattern->elements.size() != m.layers.size())
    l.Fail("Gemma4 requires one boolean attention-kind fact per layer");
  const uint64_t local_key = l.Int("attention.key_length_swa"),
                 local_value = l.Int("attention.value_length_swa"),
                 local_rope = l.Int("rope.dimension_count_swa"),
                 window = l.Int("attention.sliding_window");
  const double local_base = l.Real("rope.freq_base_swa");
  if (local_key != local_value || local_rope != local_key ||
      m.rope.width != m.key_head_width ||
      m.key_head_width != m.value_head_width)
    l.Fail("Gemma4 requires full-width equal K/V head geometry per kind");
  m.final_logit_softcap = l.Real("final_logit_softcapping");
  const auto count = l.Int("expert_count", 0, false);
  if (count) {
    RoutedExpertsDescriptor e;
    e.expert_count = count;
    e.experts_per_token = l.Int("expert_used_count");
    e.feed_forward_width = l.Int("expert_feed_forward_length");
    if (!e.experts_per_token || !e.feed_forward_width ||
        e.experts_per_token > e.expert_count)
      l.Fail("invalid Gemma4 selected expert count");
    m.routed_experts = e;
  } else if (!m.layer_input_width && (l.Field("expert_used_count") ||
                                      l.Field("expert_feed_forward_length") ||
                                      l.Field("expert_count"))) {
    // Existing layer-input catalogs may explicitly declare zero experts.
    // Plain profiles must not silently reinterpret malformed routed metadata.
    l.Fail("incomplete Gemma4 routed metadata");
  }
  for (auto &d : m.layers) {
    const auto *local = std::get_if<bool>(&pattern->elements[d.index]);
    if (!local)
      l.Fail("padded layer kind must be boolean");
    d.key_head_width = *local ? local_key : m.key_head_width;
    d.value_head_width = *local ? local_value : m.value_head_width;
    d.attention_window = *local ? window : 0;
    d.rope_width = *local ? local_rope : m.rope.width;
    d.rope_base = *local ? local_base : m.rope.base;
  }
}
void BindPaddedDecoderGlobals(const Loader &l, ModelDescriptor &m) {
  l.Bind(m, m.globals, "rope_frequencies", {m.rope.width / 2});
  if (m.layer_input_width) {
    const auto width = Product(m.layer_input_width, m.layers.size());
    l.Bind(m, m.globals, "layer_input_projection", {m.embedding_width, width});
    l.Bind(m, m.globals, "layer_input_embedding", {width, m.vocabulary_size});
    l.Bind(m, m.globals, "layer_input_norm", {m.layer_input_width});
  }
}
void BindPaddedDecoderLayer(const Loader &l, const ModelDescriptor &m,
                            LayerDescriptor &d) {
  const auto E = m.embedding_width;
  l.Bind(m, d.tensors, "layer_output_scale", {1}, d.index);
  if (m.layer_input_width) {
    l.Bind(m, d.tensors, "layer_input_gate", {E, m.layer_input_width}, d.index);
    l.Bind(m, d.tensors, "layer_input_output", {m.layer_input_width, E},
           d.index);
    l.Bind(m, d.tensors, "layer_input_post_norm", {E}, d.index);
  }
  if (m.routed_experts) {
    const auto &e = *m.routed_experts;
    for (const char *role : {"expert_input_norm", "dense_branch_norm",
                             "expert_branch_norm", "expert_router_scale"})
      l.Bind(m, d.tensors, role, {E}, d.index);
    l.Bind(m, d.tensors, "expert_router", {E, e.expert_count}, d.index);
    l.Bind(m, d.tensors, "expert_down_scale", {e.expert_count}, d.index);
    l.BindExpert(m, d.tensors, "expert_gate_up", E,
                 Product(2, e.feed_forward_width), e.expert_count, d.index);
    l.BindExpert(m, d.tensors, "expert_down", e.feed_forward_width, E,
                 e.expert_count, d.index);
  }
}
void ReadGatedDeltaFacts(const Loader &l, ModelDescriptor &m) {
  auto sections = l.Field("rope.dimension_sections");
  if (!sections)
    l.Fail("missing required metadata: " + l.prefix +
           "rope.dimension_sections");
  std::vector<MetadataScalar> values;
  if (sections->source_type == 9) {
    if (sections->elements_omitted || sections->element_count != 4 ||
        sections->elements.size() != 4)
      l.Fail("RoPE sections must have length4");
    values = sections->elements;
  } else
    values.assign(4, sections->scalar);
  uint64_t sum = 0;
  for (size_t i = 0; i < 4; ++i) {
    m.rope.sections[i] = l.Integer(values[i], "rope.dimension_sections", false);
    sum += m.rope.sections[i];
  }
  if (!sum || Product(sum, 2) != m.rope.width)
    l.Fail("RoPE sections must sum to half RoPE width");
  SsmDescriptor s;
  s.convolution_kernel = l.Int("ssm.conv_kernel");
  s.inner_width = l.Int("ssm.inner_size");
  s.state_width = l.Int("ssm.state_size");
  s.key_heads = l.Int("ssm.group_count");
  s.value_heads = l.Int("ssm.time_step_rank");
  if (s.inner_width % s.value_heads ||
      s.inner_width / s.value_heads != s.state_width ||
      s.value_heads % s.key_heads)
    l.Fail("unsupported/inconsistent SSM head geometry");
  auto conv_width = Product(s.state_width, 2 * s.key_heads + s.value_heads);
  s.convolution_history_elements =
      Product(s.convolution_kernel - 1, conv_width);
  s.recurrent_state_elements = Product(s.state_width, s.inner_width);
  m.ssm = s;
  const auto recurrent = Recurrent(l, m.stored_layer_count);
  for (auto &d : m.layers)
    if (recurrent[d.index])
      d.kind = LayerKind::kGatedDeltaNet;
}
void BindGatedDeltaLayer(const Loader &l, const ModelDescriptor &m,
                         LayerDescriptor &d) {
  const auto &s = *m.ssm;
  const auto e = m.embedding_width;
  const auto v = Product(s.state_width, s.value_heads);
  const auto k = Product(s.state_width, s.key_heads);
  l.Bind(m, d.tensors, "recurrent_qkv", {e, 2 * k + v}, d.index);
  l.Bind(m, d.tensors, "recurrent_gate", {e, v}, d.index);
  l.Bind(m, d.tensors, "convolution", {s.convolution_kernel, 2 * k + v},
         d.index);
  l.Bind(m, d.tensors, "dt_bias", {s.value_heads}, d.index);
  l.Bind(m, d.tensors, "decay", {s.value_heads}, d.index);
  l.Bind(m, d.tensors, "beta", {e, s.value_heads}, d.index);
  l.Bind(m, d.tensors, "alpha", {e, s.value_heads}, d.index);
  l.Bind(m, d.tensors, "recurrent_norm", {s.state_width}, d.index);
  l.Bind(m, d.tensors, "recurrent_output", {v, e}, d.index);
}
} // namespace hrx::model::internal
