// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"

namespace hrx::model::internal {
namespace {
const char *FlintTensorSuffix(std::string_view role, bool layer) {
  if (layer) {
    if (role == "attention_sink")
      return "attn_sinks.weight";
    if (role == "expert_router")
      return "ffn_gate_inp.weight";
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
std::vector<bool> Pattern(const Loader &l, const char *key, size_t layers) {
  const auto *f = l.Field(key);
  if (!f || f->source_type != 9 || f->element_type != 7 ||
      f->elements_omitted || f->element_count != layers ||
      f->elements.size() != layers)
    l.Fail(std::string("expected complete boolean layer pattern: ") + key);
  std::vector<bool> values;
  for (const auto &element : f->elements) {
    const auto *value = std::get_if<bool>(&element);
    if (!value)
      l.Fail(std::string("nonboolean layer pattern: ") + key);
    values.push_back(*value);
  }
  return values;
}
void LoadFlint(const Loader &l, ModelDescriptor &m) {
  ReadDecoderGeometry(l, m);
  ReadRope(l, m, l.Real("rope.freq_base"));
  if (m.rope.width != m.key_head_width)
    l.Fail("Flint requires full-head or disabled RoPE");
  const auto sliding =
      Pattern(l, "attention.sliding_window_pattern", m.layers.size());
  const auto rope = Pattern(l, "attention.rope_pattern", m.layers.size());
  const auto window = l.Int("attention.sliding_window");
  RoutedExpertsDescriptor e;
  e.expert_count = l.Int("expert_count");
  e.experts_per_token = l.Int("expert_used_count");
  e.feed_forward_width = l.Int("expert_feed_forward_length");
  e.shared_feed_forward_width = l.Int("expert_shared_feed_forward_length");
  e.shared_expert_count = l.Int("expert_shared_count");
  e.leading_dense_layers = l.Int("leading_dense_block_count", 0, false);
  const auto *norm = l.Field("expert_weights_norm");
  const auto *normalized = norm ? std::get_if<bool>(&norm->scalar) : nullptr;
  if (e.experts_per_token > e.expert_count ||
      e.leading_dense_layers >= m.layers.size() ||
      e.shared_feed_forward_width % e.shared_expert_count ||
      l.Int("expert_gating_func") != 2 || l.Real("expert_weights_scale") != 1 ||
      !norm || norm->source_type != 7 || !normalized || !*normalized)
    l.Fail("unsupported Flint routing or shared/dense structure");
  for (const char *key : {"expert_group_count", "expert_group_used_count"})
    if (l.Int(key, 0, false))
      l.Fail(std::string("unsupported Flint grouping: ") + key);
  m.routed_experts = e;
  BindGlobals(l, m);
  BindDecoderAttentionLayers(l, m, DecoderAttention::kHeadNorm);
  for (auto &d : m.layers) {
    d.attention_window = sliding[d.index] ? window : 0;
    d.rope_enabled = rope[d.index];
    l.Bind(m, d.tensors, "attention_sink", {d.query_heads}, d.index);
    if (d.index < e.leading_dense_layers) {
      BindFeedForward(l, m, d);
    } else {
      const auto E = m.embedding_width, F = e.feed_forward_width;
      const auto S = e.shared_feed_forward_width, X = e.expert_count;
      d.feed_forward_width = F;
      l.Bind(m, d.tensors, "expert_router", {E, X}, d.index);
      l.BindExpert(m, d.tensors, "expert_gate", E, F, X, d.index);
      l.BindExpert(m, d.tensors, "expert_up", E, F, X, d.index);
      l.BindExpert(m, d.tensors, "expert_down", F, E, X, d.index);
      l.Bind(m, d.tensors, "shared_gate", {E, S}, d.index);
      l.Bind(m, d.tensors, "shared_up", {E, S}, d.index);
      l.Bind(m, d.tensors, "shared_down", {S, E}, d.index);
    }
  }
}
} // namespace
const ModelArchitecture kFlintArchitecture{"flint", LoadFlint,
                                           FlintTensorSuffix};
} // namespace hrx::model::internal
