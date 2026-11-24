// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/assembly_registry.h"
#include "tools/model/model_descriptor_internal.h"
#include <algorithm>
#include <unordered_set>

namespace hrx::model::internal {
namespace {
struct RoleName {
  const char *role;
  const char *suffix;
};
constexpr RoleName kGlobals[] = {
    {"embedding_norm", "token_embd_norm.weight"},
    {"output_residual_query", "output_res_query.weight"},
};
constexpr RoleName kLayers[] = {
    {"attention_gate", "attn_gate.weight"},
    {"query_clip", "attn_q_clip.weight"},
    {"relative_projection", "attn_rel.weight"},
    {"relative_table", "attn_rel_bias.weight"},
    {"relative_clip", "attn_rel_clip.weight"},
    {"sink_projection", "attn_sink_proj.weight"},
    {"key_convolution", "attn_k_conv.weight"},
    {"value_convolution", "attn_v_conv.weight"},
    {"attention_post_convolution", "attn_post_conv.weight"},
    {"ffn_post_convolution", "ffn_post_conv.weight"},
    {"key_dynamic_convolution", "attn_k_conv_proj.weight"},
    {"value_dynamic_convolution", "attn_v_conv_proj.weight"},
    {"query_input_norm", "attn_q_inp_norm.weight"},
    {"key_input_norm", "attn_k_inp_norm.weight"},
    {"value_input_norm", "attn_v_inp_norm.weight"},
    {"attention_residual_query", "attn_res_query.weight"},
    {"ffn_residual_query", "ffn_res_query.weight"},
    {"ffn_norm", "ffn_norm.weight"},
    {"expert_correction_bias", "exp_probs_b.bias"},
    {"expert_router", "ffn_gate_inp.weight"},
    {"expert_gate_up", "ffn_gate_up_exps.weight"},
    {"expert_gate_up_scale", "ffn_gate_up_exps.scale"},
    {"expert_down", "ffn_down_exps.weight"},
    {"expert_down_scale", "ffn_down_exps.scale"},
    {"loop_message_query", "loop_msg_query.weight"},
    {"loop_q_down", "loop_q_ctrl_down.weight"},
    {"loop_q_gain", "loop_q_ctrl_gain.weight"},
    {"loop_q_forget", "loop_q_ctrl_forget.weight"},
    {"loop_k_down", "loop_k_ctrl_down.weight"},
    {"loop_k_gain", "loop_k_ctrl_gain.weight"},
    {"loop_k_forget", "loop_k_ctrl_forget.weight"},
    {"loop_v_down", "loop_v_ctrl_down.weight"},
    {"loop_v_gain", "loop_v_ctrl_gain.weight"},
    {"loop_v_forget", "loop_v_ctrl_forget.weight"},
    {"loop_ffn_down", "loop_ffn_ctrl_down.weight"},
    {"loop_ffn_gain", "loop_ffn_ctrl_gain.weight"},
    {"loop_ffn_forget", "loop_ffn_ctrl_forget.weight"},
};
const char *InklingTensorSuffix(std::string_view role, bool layer) {
  if (layer) {
    for (const auto &entry : kLayers)
      if (role == entry.role)
        return entry.suffix;
  } else {
    for (const auto &entry : kGlobals)
      if (role == entry.role)
        return entry.suffix;
  }
  return nullptr;
}

void LoadInkling(const Loader &l, ModelDescriptor &m) {
  const auto layers = l.Int("block_count");
  if (layers > 512)
    l.Fail("Inkling physical layer count exceeds structural limit512");
  m.stored_layer_count = layers;
  m.embedding_width = l.Int("embedding_length");
  m.training_context = l.Int("context_length");
  m.vocabulary_size = l.Int("vocab_size_unpadded");
  m.key_head_width = l.Int("attention.key_length");
  m.value_head_width = l.Int("attention.value_length");
  m.rms_epsilon = l.Real("attention.layer_norm_rms_epsilon");
  m.rope.width = l.Int("rope.dimension_count", {}, false);
  if (m.rope.width || m.key_head_width != m.value_head_width ||
      l.Int("attention.key_length_swa") != m.key_head_width ||
      l.Int("attention.value_length_swa") != m.value_head_width ||
      l.Int("nextn_predict_layers", 0, false))
    l.Fail("Inkling requires NoPE, equal local/full head widths and no MTP");
  m.rope.scaling_kind = "none";
  Inkling2Descriptor f;
  f.padded_vocabulary_size = l.Int("vocab_size");
  f.relative_width = l.Int("attention.relative_length");
  f.relative_extent = l.Int("attention.relative_extent");
  f.convolution_taps = l.Int("shortconv.l_cache");
  f.residual_block_layers = l.Int("attn_res.block_size");
  f.loop_start = l.Int("loop.start");
  f.loop_end = l.Int("loop.end");
  f.loop_passes = l.Int("loop.count");
  f.loop_gate_rank = l.Int("loop.gate_rank");
  f.log_scale_floor = l.Int("attention.log_scale_floor");
  f.qk_clip = l.Real("attention.qk_clip");
  f.relative_clip = l.Real("attention.relative_clip");
  f.log_scale_alpha = l.Real("attention.log_scale_alpha", {}, false);
  f.expert_weights_scale = l.Real("expert_weights_scale");
  f.situ_beta = l.Real("activation.situ_beta");
  f.situ_linear_beta = l.Real("activation.situ_linear_beta");
  f.final_logit_softcap = l.Real("final_logit_softcapping");
  if (f.padded_vocabulary_size < m.vocabulary_size || f.convolution_taps < 2 ||
      f.convolution_taps > 64 || f.loop_start >= f.loop_end ||
      f.loop_end > layers || f.loop_start % f.residual_block_layers ||
      f.loop_end % f.residual_block_layers || f.loop_passes < 2 ||
      f.log_scale_alpha < 0 ||
      (f.loop_passes - 1) > (512 - layers) / (f.loop_end - f.loop_start))
    l.Fail("invalid Inkling vocabulary, convolution, loop or scaling geometry");
  if (const auto *field = l.Field("loop.varying")) {
    const auto *varying = std::get_if<bool>(&field->scalar);
    if (field->source_type != 7 || !varying || *varying)
      l.Fail("unsupported varying Inkling loop");
  }
  const auto *window_pattern = l.Field("attention.sliding_window_pattern");
  if (!window_pattern || window_pattern->source_type != 9 ||
      window_pattern->element_type != 7 || window_pattern->elements_omitted ||
      window_pattern->elements.size() != layers ||
      window_pattern->element_count != layers)
    l.Fail("Inkling requires one boolean attention-window entry per layer");
  const auto window = l.Int("attention.sliding_window");
  auto heads = l.Dimensions("attention.head_count", layers);
  auto kv_heads = l.Dimensions("attention.head_count_kv", layers);
  auto ff = l.Dimensions("expert_feed_forward_length", layers);
  const auto dense_ff = l.Dimensions("feed_forward_length", layers);
  RoutedExpertsDescriptor experts;
  experts.expert_count = l.Int("expert_count");
  experts.experts_per_token = l.Int("expert_used_count");
  experts.feed_forward_width = ff.front();
  if (experts.experts_per_token > experts.expert_count ||
      l.Int("expert_shared_count", 0, false) ||
      l.Int("expert_group_count", 0, false) ||
      l.Int("leading_dense_block_count", 0, false))
    l.Fail("unsupported Inkling routed expert geometry");
  m.inkling2 = f;
  m.routed_experts = experts;
  const auto E = m.embedding_width;
  l.Bind(m, m.globals, "token_embedding", {E, f.padded_vocabulary_size});
  l.Bind(m, m.globals, "embedding_norm", {E});
  l.Bind(m, m.globals, "output", {E, f.padded_vocabulary_size});
  l.Bind(m, m.globals, "output_norm", {E});
  l.Bind(m, m.globals, "output_residual_query", {E});
  for (uint32_t i = 0; i < layers; ++i) {
    const auto *local = std::get_if<bool>(&window_pattern->elements[i]);
    if (!local || !kv_heads[i] || heads[i] % kv_heads[i] ||
        ff[i] != experts.feed_forward_width || dense_ff[i] != ff[i])
      l.Fail("invalid Inkling attention/expert layer geometry");
    LayerDescriptor d;
    d.index = i;
    d.attention_ordinal = i;
    d.query_heads = heads[i];
    d.kv_heads = kv_heads[i];
    d.feed_forward_width = ff[i];
    d.attention_window = *local ? window : 0;
    d.rope_enabled = false;
    const auto Q = Product(heads[i], m.key_head_width);
    const auto KV = Product(kv_heads[i], m.key_head_width);
    const auto X = experts.expert_count, F = ff[i];
    auto bind = [&](const char *role, std::initializer_list<uint64_t> shape) {
      l.Bind(m, d.tensors, role, shape, i);
      if (d.tensors.back().tensor.rank != shape.size())
        l.Fail("Inkling tensor original rank mismatch: " +
               d.tensors.back().tensor.name);
    };
    bind("query", {E, Q});
    bind("key", {E, KV});
    bind("value", {E, KV});
    bind("attention_output", {Q, E});
    bind("attention_gate", {E, Q});
    bind("query_clip", {m.key_head_width, heads[i]});
    bind("relative_projection", {E, Product(f.relative_width, heads[i])});
    bind("relative_table",
         {f.relative_width, *local ? window : f.relative_extent});
    bind("relative_clip", {f.relative_width, heads[i]});
    bind("sink_projection", {E, heads[i]});
    bind("key_convolution", {f.convolution_taps, KV});
    bind("value_convolution", {f.convolution_taps, KV});
    bind("attention_post_convolution", {f.convolution_taps, E});
    bind("ffn_post_convolution", {f.convolution_taps, E});
    if (*local) {
      bind("input_norm", {E});
    } else {
      for (const auto *role :
           {"query_input_norm", "key_input_norm", "value_input_norm"})
        bind(role, {E});
      bind("key_dynamic_convolution",
           {E, Product(f.convolution_taps, kv_heads[i])});
      bind("value_dynamic_convolution",
           {E, Product(f.convolution_taps, kv_heads[i])});
    }
    if (i) {
      if (*local)
        bind("attention_residual_query", {E});
      else
        bind("attention_residual_query", {E, 3});
    }
    bind("ffn_residual_query", {E});
    bind("ffn_norm", {E});
    bind("expert_router", {E, X});
    bind("expert_correction_bias", {X});
    bind("expert_gate_up", {E, Product(2, F), X});
    bind("expert_down", {F, E, X});
    for (const auto *role : {"expert_gate_up", "expert_down"}) {
      const auto &weight =
          *std::find_if(d.tensors.begin(), d.tensors.end(),
                        [&](const auto &b) { return b.role == role; });
      if (weight.tensor.storage_type == 40) {
        const auto scale_role = std::string(role) + "_scale";
        l.Bind(m, d.tensors, scale_role, {X}, i);
        const auto &scale = d.tensors.back().tensor;
        if (scale.rank != 1 || scale.storage_type != 0)
          l.Fail("Inkling expert scale requires rank1 F32: " + scale.name);
      }
    }
    if (i >= f.loop_start && i < f.loop_end) {
      bind("loop_message_query", {E, 4});
      for (const char *controller : {"q", "k", "v", "ffn"}) {
        const auto prefix = std::string("loop_") + controller;
        bind((prefix + "_down").c_str(), {Product(2, E), f.loop_gate_rank});
        bind((prefix + "_gain").c_str(), {f.loop_gate_rank, E});
        bind((prefix + "_forget").c_str(), {f.loop_gate_rank, E});
      }
    }
    m.layers.push_back(std::move(d));
  }
  std::unordered_set<std::string> bound;
  for (const auto &b : m.globals)
    bound.insert(b.tensor.name);
  for (const auto &layer : m.layers)
    for (const auto &b : layer.tensors)
      bound.insert(b.tensor.name);
  for (const auto &t : l.catalog.tensors)
    if (!bound.count(t.name))
      l.Fail("unbound Inkling tensor: " + t.name);
}
} // namespace
const ModelArchitecture kInkling2LoopArchitecture{"inkling2_loop", LoadInkling,
                                                  InklingTensorSuffix};
} // namespace hrx::model::internal
