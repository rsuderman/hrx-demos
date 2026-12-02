// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *MuseGlimmerTensorSuffix(std::string_view role, bool layer) {
  if (layer) {
    if (role == "attention_post_norm")
      return "post_attention_norm.weight";
    if (role == "ffn_norm")
      return "ffn_norm.weight";
    if (role == "ffn_post_norm")
      return "post_ffw_norm.weight";
    if (role == "attention_gate")
      return "attn_gate.weight";
  }
  return OrdinaryTensorSuffix(role, layer);
}
void LoadMuseGlimmer(const Loader &l, ModelDescriptor &m) {
  ReadDecoderDimensions(l, m);
  ReadRope(l, m, l.Real("rope.freq_base"));
  if (l.Real("logit_scale") != double(float(0.1961161345243454)) ||
      l.Real("final_logit_softcapping") != 20 ||
      ((m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear") ||
       m.rope.scaling_factor != 1))
    l.Fail("unsupported Muse-Glimmer output or rotary policy");
  const auto window = l.Int("attention.sliding_window");
  const auto *pattern = l.Field("attention.sliding_window_pattern");
  if (!pattern)
    l.Fail("missing Muse-Glimmer attention pattern");
  const bool array = pattern->source_type == 9;
  if (array && (pattern->element_type != 7 || pattern->elements_omitted ||
                pattern->element_count != m.layers.size() ||
                pattern->elements.size() != m.layers.size()))
    l.Fail("Muse-Glimmer requires one boolean window flag per layer");
  if (!array && l.Int("attention.sliding_window_pattern") != 4)
    l.Fail("unsupported Muse-Glimmer attention interval");
  BindGlobals(l, m);
  for (auto &d : m.layers) {
    const bool local = d.index % 4 != 3;
    if (array) {
      const auto *flag = std::get_if<bool>(&pattern->elements[d.index]);
      if (!flag || *flag != local)
        l.Fail("unsupported Muse-Glimmer attention-window schedule");
    }
    d.attention_ordinal = d.index;
    d.attention_window = local ? window : 0;
    d.rope_enabled = local;
    d.rope_base = m.rope.base;
    d.rope_width = local ? m.key_head_width : 0;
    l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "attention_post_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "ffn_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "ffn_post_norm", {m.embedding_width}, d.index);
    BindFeedForward(l, m, d);
    const auto q = Product(m.key_head_width, d.query_heads);
    BindAttention(l, m, d, q);
    BindHeadNorms(l, m, d);
    l.Bind(m, d.tensors, "attention_gate", {m.embedding_width, q}, d.index);
  }
  for (const auto &t : l.catalog.tensors)
    if (t.name.find(".bias") != std::string::npos)
      l.Fail("unsupported Muse-Glimmer bias tensor: " + t.name);
}
} // namespace
const ModelArchitecture kMuseGlimmerArchitecture{
    "muse-glimmer", LoadMuseGlimmer, MuseGlimmerTensorSuffix};
} // namespace hrx::model::internal
