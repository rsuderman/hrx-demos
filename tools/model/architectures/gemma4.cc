// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *Suffix(std::string_view role, bool layer) {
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
  if (role == "attention_post_norm")
    return "post_attention_norm.weight";
  if (role == "ffn_norm")
    return "ffn_norm.weight";
  if (role == "ffn_post_norm")
    return "post_ffw_norm.weight";
  if (role == "layer_output_scale")
    return "layer_output_scale.weight";
  if (role == "expert_router")
    return "ffn_gate_inp.weight";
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
  return HeadNormTensorSuffix(role);
}
void Load(const Loader &l, ModelDescriptor &m) {
  ReadDecoderGeometry(l, m);
  ReadRope(l, m, l.Real("rope.freq_base"));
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
  BindGlobals(l, m);
  l.Bind(m, m.globals, "rope_frequencies", {m.rope.width / 2});
  if (m.layer_input_width) {
    const auto width = Product(m.layer_input_width, m.layers.size());
    l.Bind(m, m.globals, "layer_input_projection", {m.embedding_width, width});
    l.Bind(m, m.globals, "layer_input_embedding", {width, m.vocabulary_size});
    l.Bind(m, m.globals, "layer_input_norm", {m.layer_input_width});
  }
  for (auto &d : m.layers) {
    const auto *local = std::get_if<bool>(&pattern->elements[d.index]);
    if (!local)
      l.Fail("Gemma4 layer kind must be boolean");
    d.attention_ordinal = d.index;
    d.key_head_width = *local ? local_key : m.key_head_width;
    d.value_head_width = *local ? local_value : m.value_head_width;
    d.attention_window = *local ? window : 0;
    d.rope_width = *local ? local_rope : m.rope.width;
    d.rope_base = *local ? local_base : m.rope.base;
    const auto E = m.embedding_width, H = d.key_head_width;
    for (const char *role :
         {"input_norm", "attention_post_norm", "ffn_norm", "ffn_post_norm"})
      l.Bind(m, d.tensors, role, {E}, d.index);
    l.Bind(m, d.tensors, "layer_output_scale", {1}, d.index);
    l.Bind(m, d.tensors, "query_norm", {H}, d.index);
    l.Bind(m, d.tensors, "key_norm", {H}, d.index);
    l.Bind(m, d.tensors, "query", {E, Product(d.query_heads, H)}, d.index);
    l.Bind(m, d.tensors, "key", {E, Product(d.kv_heads, H)}, d.index);
    // Routed global V aliases raw K; layer-input profiles store explicit V.
    if (*local || m.layer_input_width)
      l.Bind(m, d.tensors, "value", {E, Product(d.kv_heads, H)}, d.index);
    l.Bind(m, d.tensors, "attention_output", {Product(d.query_heads, H), E},
           d.index);
    BindFeedForward(l, m, d);
    if (m.layer_input_width) {
      l.Bind(m, d.tensors, "layer_input_gate", {E, m.layer_input_width},
             d.index);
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
  for (const auto &t : l.catalog.tensors) {
    bool bound = false;
    for (const auto &b : m.globals)
      bound |= b.tensor.name == t.name;
    for (const auto &d : m.layers)
      for (const auto &b : d.tensors)
        bound |= b.tensor.name == t.name;
    if (!bound)
      l.Fail("unsupported Gemma4 ordinary tensor: " + t.name);
  }
}
} // namespace
const ModelArchitecture kGemma4Architecture{"gemma4", Load, Suffix};
} // namespace hrx::model::internal
