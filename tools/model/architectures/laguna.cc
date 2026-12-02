// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *LagunaTensorSuffix(std::string_view role, bool layer) {
  if (layer) {
    if (role == "post_norm")
      return "ffn_norm.weight";
    if (role == "attention_gate")
      return "attn_gate.weight";
    if (role == "expert_router")
      return "ffn_gate_inp.weight";
    if (role == "expert_bias")
      return "exp_probs_b.bias";
    if (role == "expert_gate")
      return "ffn_gate_exps.weight";
    if (role == "expert_up")
      return "ffn_up_exps.weight";
    if (role == "expert_down")
      return "ffn_down_exps.weight";
    if (role == "shared_gate")
      return "ffn_gate_shexp.weight";
    if (role == "shared_up")
      return "ffn_up_shexp.weight";
    if (role == "shared_down")
      return "ffn_down_shexp.weight";
  }
  return OrdinaryTensorSuffix(role, layer);
}
void LoadLaguna(const Loader &l, ModelDescriptor &m) {
  ReadDecoderGeometry(l, m);
  ReadRope(l, m, l.Real("rope.freq_base"));
  const auto window = l.Int("attention.sliding_window");
  const auto local_base = l.Real("rope.freq_base_swa");
  const auto local_width = l.Int("rope.dimension_count_swa");
  if (l.Int("attention.sliding_window_pattern", 4) != 4 ||
      l.Int("leading_dense_block_count") != 1 ||
      l.Int("expert_gating_func") != 2 ||
      l.Real("expert_weights_scale") != 2.5 ||
      l.Int("expert_shared_count", 1) != 1 ||
      l.Int("expert_group_count", 0, false) ||
      l.Int("expert_group_used_count", 0, false))
    l.Fail("unsupported Laguna routing or layer schedule");
  const auto *norm = l.Field("expert_weights_norm");
  const auto *value = norm ? std::get_if<bool>(&norm->scalar) : nullptr;
  if (!norm || norm->source_type != 7 || !value || !*value)
    l.Fail("Laguna requires normalized selected sigmoid probabilities");
  RoutedExpertsDescriptor e;
  e.leading_dense_layers = 1;
  e.expert_count = l.Int("expert_count");
  e.experts_per_token = l.Int("expert_used_count");
  e.feed_forward_width = l.Int("expert_feed_forward_length");
  e.shared_feed_forward_width = l.Int("expert_shared_feed_forward_length");
  if (e.experts_per_token > e.expert_count || local_width > m.key_head_width ||
      local_width % 2)
    l.Fail("invalid Laguna expert or local rotary dimensions");
  m.routed_experts = e;
  BindGlobals(l, m);
  BindDecoderAttentionLayers(l, m, DecoderAttention::kHeadNorm);
  for (auto &d : m.layers) {
    const bool local = d.index % 4 != 0;
    d.attention_window = local ? window : 0;
    d.rope_base = local ? local_base : m.rope.base;
    d.rope_width = local ? local_width : m.rope.width;
    l.Bind(m, d.tensors, "attention_gate", {m.embedding_width, d.query_heads},
           d.index);
    if (!d.index) {
      BindFeedForward(l, m, d);
      continue;
    }
    l.Bind(m, d.tensors, "expert_router", {m.embedding_width, e.expert_count},
           d.index);
    l.Bind(m, d.tensors, "expert_bias", {e.expert_count}, d.index);
    l.BindExpert(m, d.tensors, "expert_gate", m.embedding_width,
                 e.feed_forward_width, e.expert_count, d.index);
    l.BindExpert(m, d.tensors, "expert_up", m.embedding_width,
                 e.feed_forward_width, e.expert_count, d.index);
    l.BindExpert(m, d.tensors, "expert_down", e.feed_forward_width,
                 m.embedding_width, e.expert_count, d.index);
    l.Bind(m, d.tensors, "shared_gate",
           {m.embedding_width, e.shared_feed_forward_width}, d.index);
    l.Bind(m, d.tensors, "shared_up",
           {m.embedding_width, e.shared_feed_forward_width}, d.index);
    l.Bind(m, d.tensors, "shared_down",
           {e.shared_feed_forward_width, m.embedding_width}, d.index);
  }
}
} // namespace
const ModelArchitecture kLagunaArchitecture{"laguna", LoadLaguna,
                                            LagunaTensorSuffix};
} // namespace hrx::model::internal
