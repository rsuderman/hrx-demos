// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/architectures/qwen35moe_capabilities.h"
#include "tools/model/assembly_registry.h"

namespace hrx::model::internal {
namespace {
const char *Qwen35MoeTensorSuffix(std::string_view role, bool is_layer) {
  if (is_layer) {
    if (const auto *suffix = RoutedExpertWeightSuffix(role))
      return suffix;
    if (role == "shared_gate")
      return "ffn_gate_shexp.weight";
    if (role == "shared_up")
      return "ffn_up_shexp.weight";
    if (role == "shared_down")
      return "ffn_down_shexp.weight";
    if (role == "shared_router")
      return "ffn_gate_inp_shexp.weight";
  }
  return Qwen35TensorSuffix(role, is_layer);
}
void LoadQwen35Moe(const Loader &l, ModelDescriptor &m) {
  RoutedExpertsDescriptor e;
  e.expert_count = l.Int("expert_count");
  e.experts_per_token = l.Int("expert_used_count");
  e.feed_forward_width = l.Int("expert_feed_forward_length");
  e.shared_feed_forward_width = l.Int("expert_shared_feed_forward_length");
  for (const char *key :
       {"expert_shared_count", "expert_group_count", "expert_group_used_count",
        "leading_dense_block_count"})
    if (l.Int(key, 0, false))
      l.Fail(std::string("unsupported Qwen35MoE policy: ") + key);
  if (l.Int("expert_gating_func", 1) != 1 ||
      l.Real("expert_weights_scale", 1) != 1)
    l.Fail("Qwen35MoE requires normalized softmax routing");
  if (const auto *f = l.Field("expert_weights_norm")) {
    const auto *v = std::get_if<bool>(&f->scalar);
    if (f->source_type != 7 || !v || !*v)
      l.Fail("Qwen35MoE requires normalized selected weights");
  }
  m.routed_experts = e;
  LoadQwen35Backbone(l, m, true);
  for (auto &layer : m.layers) {
    const auto E = m.embedding_width, S = e.shared_feed_forward_width;
    BindRoutedExpertWeights(l, m, e, layer);
    l.Bind(m, layer.tensors, "shared_gate", {E, S}, layer.index);
    l.Bind(m, layer.tensors, "shared_up", {E, S}, layer.index);
    l.Bind(m, layer.tensors, "shared_down", {S, E}, layer.index);
    l.Bind(m, layer.tensors, "shared_router", {E}, layer.index);
  }
  std::string error;
  if (!CheckQwen35MoeCapabilities(m, &error))
    l.Fail(error);
}
} // namespace
const ModelArchitecture kQwen35MoeArchitecture{"qwen35moe", LoadQwen35Moe,
                                               Qwen35MoeTensorSuffix};
} // namespace hrx::model::internal
