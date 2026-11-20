// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *Suffix(std::string_view role, bool layer) {
  if (layer) {
    if (role == "expert_router")
      return "ffn_gate_inp.weight";
    if (role == "expert_correction_bias")
      return "exp_probs_b.bias";
    if (role == "expert_gate")
      return "ffn_gate_exps.weight";
    if (role == "expert_up")
      return "ffn_up_exps.weight";
    if (role == "expert_down")
      return "ffn_down_exps.weight";
  }
  return Lfm2TensorSuffix(role, layer);
}
void Load(const Loader &l, ModelDescriptor &m) {
  ReadDecoderGeometry(l, m, true);
  RoutedExpertsDescriptor e;
  e.expert_count = l.Int("expert_count");
  e.experts_per_token = l.Int("expert_used_count");
  e.feed_forward_width = l.Int("expert_feed_forward_length");
  e.leading_dense_layers = l.Int("leading_dense_block_count", {}, false);
  if (e.experts_per_token > e.expert_count ||
      e.leading_dense_layers >= m.layers.size())
    l.Fail("invalid LFM2MoE expert or leading dense count");
  if (l.Int("expert_gating_func") != 2 ||
      l.Real("expert_weights_scale", 1) != 1)
    l.Fail("LFM2MoE requires normalized sigmoid routing");
  if (const auto *field = l.Field("expert_weights_norm")) {
    const auto *value = std::get_if<bool>(&field->scalar);
    if (field->source_type != 7 || !value || !*value)
      l.Fail("LFM2MoE requires normalized selected probabilities");
  }
  for (const char *key :
       {"expert_shared_feed_forward_length", "expert_shared_count",
        "expert_group_count", "expert_group_used_count"})
    if (l.Int(key, 0, false))
      l.Fail(std::string("unsupported LFM2MoE feature: ") + key);
  m.routed_experts = e;
  for (auto &layer : m.layers) {
    if (layer.index < e.leading_dense_layers) {
      BindFeedForward(l, m, layer);
      continue;
    }
    l.Bind(m, layer.tensors, "expert_router",
           {m.embedding_width, e.expert_count}, layer.index);
    l.Bind(m, layer.tensors, "expert_correction_bias", {e.expert_count},
           layer.index);
    l.BindExpert(m, layer.tensors, "expert_gate", m.embedding_width,
                 e.feed_forward_width, e.expert_count, layer.index);
    l.BindExpert(m, layer.tensors, "expert_up", m.embedding_width,
                 e.feed_forward_width, e.expert_count, layer.index);
    l.BindExpert(m, layer.tensors, "expert_down", e.feed_forward_width,
                 m.embedding_width, e.expert_count, layer.index);
  }
  BindLfm2Backbone(l, m);
}
} // namespace
const ModelArchitecture kLfm2MoeArchitecture{"lfm2moe", Load, Suffix};
} // namespace hrx::model::internal
