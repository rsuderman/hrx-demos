// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *GptOssTensorSuffix(std::string_view role, bool layer) {
  if (!layer)
    return nullptr;
  if (role == "post_norm")
    return "post_attention_norm.weight";
  if (role == "attention_output_bias")
    return "attn_output.bias";
  if (role == "attention_sink")
    return "attn_sinks.weight";
  if (role == "expert_router")
    return "ffn_gate_inp.weight";
  if (role == "expert_router_bias")
    return "ffn_gate_inp.bias";
  if (role == "expert_gate")
    return "ffn_gate_exps.weight";
  if (role == "expert_up")
    return "ffn_up_exps.weight";
  if (role == "expert_down")
    return "ffn_down_exps.weight";
  if (role == "expert_gate_bias")
    return "ffn_gate_exps.bias";
  if (role == "expert_up_bias")
    return "ffn_up_exps.bias";
  if (role == "expert_down_bias")
    return "ffn_down_exps.bias";
  return DecoderTensorSuffix(role, layer, DecoderAttention::kBiased);
}
void LoadGptOss(const Loader &l, ModelDescriptor &m) {
  RejectHeadNorms(l, "GPT-OSS");
  ReadDecoderGeometry(l, m);
  ReadRope(l, m, l.Real("rope.freq_base"));
  const auto window = l.Int("attention.sliding_window");
  // GPT-OSS alternates local and full attention, beginning with local.
  if (l.Int("attention.sliding_window_pattern", 2) != 2)
    l.Fail("unsupported GPT-OSS attention pattern");
  RoutedExpertsDescriptor e;
  e.expert_count = l.Int("expert_count");
  e.experts_per_token = l.Int("expert_used_count");
  e.feed_forward_width = l.Int("expert_feed_forward_length");
  if (e.experts_per_token > e.expert_count ||
      l.Int("expert_gating_func", 3) != 3 ||
      l.Real("expert_weights_scale", 1) != 1)
    l.Fail("GPT-OSS requires selected-logit softmax routing");
  if (const auto *f = l.Field("expert_weights_norm")) {
    const auto *v = std::get_if<bool>(&f->scalar);
    if (f->source_type != 7 || !v || *v)
      l.Fail("GPT-OSS does not renormalize full-softmax expert weights");
  }
  for (const char *k :
       {"expert_shared_count", "expert_shared_feed_forward_length",
        "expert_group_count", "expert_group_used_count",
        "leading_dense_block_count"})
    if (l.Int(k, 0, false))
      l.Fail(std::string("unsupported GPT-OSS feature: ") + k);
  m.routed_experts = e;
  BindGlobals(l, m);
  for (auto &d : m.layers) {
    d.attention_ordinal = d.index;
    d.rope_width = m.rope.width;
    d.attention_window = d.index % 2 ? 0 : window;
    const auto E = m.embedding_width, F = e.feed_forward_width,
               X = e.expert_count;
    const auto Q = Product(d.query_heads, m.key_head_width),
               KV = Product(d.kv_heads, m.key_head_width);
    l.Bind(m, d.tensors, "input_norm", {E}, d.index);
    l.Bind(m, d.tensors, "post_norm", {E}, d.index);
    BindAttention(l, m, d, Q);
    l.Bind(m, d.tensors, "query_bias", {Q}, d.index);
    l.Bind(m, d.tensors, "key_bias", {KV}, d.index);
    l.Bind(m, d.tensors, "value_bias", {KV}, d.index);
    l.Bind(m, d.tensors, "attention_output_bias", {E}, d.index);
    l.Bind(m, d.tensors, "attention_sink", {d.query_heads}, d.index);
    l.Bind(m, d.tensors, "expert_router", {E, X}, d.index);
    l.Bind(m, d.tensors, "expert_router_bias", {X}, d.index);
    l.BindExpert(m, d.tensors, "expert_gate", E, F, X, d.index);
    l.BindExpert(m, d.tensors, "expert_up", E, F, X, d.index);
    l.BindExpert(m, d.tensors, "expert_down", F, E, X, d.index);
    l.Bind(m, d.tensors, "expert_gate_bias", {F, X}, d.index);
    l.Bind(m, d.tensors, "expert_up_bias", {F, X}, d.index);
    l.Bind(m, d.tensors, "expert_down_bias", {E, X}, d.index);
  }
}
} // namespace
const ModelArchitecture kGptOssArchitecture{"gpt-oss", LoadGptOss,
                                            GptOssTensorSuffix};
} // namespace hrx::model::internal
