// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *MellumTensorSuffix(std::string_view role, bool layer) {
  if (layer) {
    if (role == "expert_router")
      return "ffn_gate_inp.weight";
    if (role == "expert_gate")
      return "ffn_gate_exps.weight";
    if (role == "expert_up")
      return "ffn_up_exps.weight";
    if (role == "expert_down")
      return "ffn_down_exps.weight";
  }
  return OrdinaryTensorSuffix(role, layer);
}
void LoadMellum(const Loader &l, ModelDescriptor &m) {
  ReadDecoderGeometry(l, m);
  ReadRope(l, m, l.Real("rope.freq_base"));
  const auto window = l.Int("attention.sliding_window");
  const auto local_base = l.Real("rope.freq_base_swa");
  const auto *pattern = l.Field("attention.sliding_window_pattern");
  if (!pattern || pattern->source_type != 9 || pattern->element_type != 7 ||
      pattern->elements_omitted || pattern->element_count != m.layers.size() ||
      pattern->elements.size() != m.layers.size())
    l.Fail("Mellum requires one boolean attention-window flag per layer");
  RoutedExpertsDescriptor experts;
  experts.expert_count = l.Int("expert_count");
  experts.experts_per_token = l.Int("expert_used_count");
  experts.feed_forward_width = l.Int("expert_feed_forward_length");
  if (experts.experts_per_token > experts.expert_count)
    l.Fail("expert_used_count exceeds expert_count");
  for (const char *key :
       {"expert_shared_feed_forward_length", "expert_shared_count",
        "expert_group_count", "expert_group_used_count",
        "leading_dense_block_count"})
    if (l.Int(key, 0, false))
      l.Fail(std::string("unsupported Mellum feature: ") + key);
  if (l.Int("expert_gating_func", 1) != 1 ||
      l.Real("expert_weights_scale", 1) != 1)
    l.Fail("Mellum requires normalized softmax routing");
  if (const auto *field = l.Field("expert_weights_norm")) {
    const auto *value = std::get_if<bool>(&field->scalar);
    if (field->source_type != 7 || !value || !*value)
      l.Fail("Mellum requires normalized selected expert weights");
  }
  for (const auto &tensor : l.catalog.tensors)
    if (tensor.name.find("_shexp") != std::string::npos ||
        tensor.name.find(".bias") != std::string::npos ||
        tensor.name.find("exp_probs_b") != std::string::npos)
      l.Fail("unsupported Mellum shared expert or bias tensor: " + tensor.name);
  m.routed_experts = experts;
  BindGlobals(l, m);
  BindDecoderAttentionLayers(l, m, DecoderAttention::kHeadNorm);
  for (auto &layer : m.layers) {
    const auto *local = std::get_if<bool>(&pattern->elements[layer.index]);
    if (!local)
      l.Fail("Mellum attention-window flag must be boolean");
    layer.attention_window = *local ? window : 0;
    layer.rope_base = *local ? local_base : m.rope.base;
    l.Bind(m, layer.tensors, "expert_router",
           {m.embedding_width, experts.expert_count}, layer.index);
    l.BindExpert(m, layer.tensors, "expert_gate", m.embedding_width,
                 experts.feed_forward_width, experts.expert_count, layer.index);
    l.BindExpert(m, layer.tensors, "expert_up", m.embedding_width,
                 experts.feed_forward_width, experts.expert_count, layer.index);
    l.BindExpert(m, layer.tensors, "expert_down", experts.feed_forward_width,
                 m.embedding_width, experts.expert_count, layer.index);
  }
}
} // namespace
const ModelArchitecture kMellumArchitecture{"mellum", LoadMellum,
                                            MellumTensorSuffix};
} // namespace hrx::model::internal
