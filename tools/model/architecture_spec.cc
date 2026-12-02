// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/architecture_spec.h"
#include "tools/model/model_descriptor_internal.h"
namespace hrx::model {
namespace {
// Still-imperative entries expose only shared feature eligibility here. Their
// reader/emitter continues to own every custom policy until its atomic
// migration.
constexpr ArchitectureSpec
Custom(const char *family, FeedForward ffn = FeedForward::kDense,
       DecoderAttention attention = DecoderAttention::kPlain) {
  return {family,
          family,
          attention,
          DecoderRotary::kPlain,
          TextVision::kNone,
          0,
          SourcePublication::kEos,
          0,
          ffn,
          false};
}
} // namespace
const ArchitectureSpec *FindArchitectureSpec(std::string_view family) {
  static constexpr ArchitectureSpec entries[] = {
      {"qwen2", "qwen2", DecoderAttention::kBiased, DecoderRotary::kPlain,
       TextVision::kNone, 10000},
      {"qwen2vl", "qwen2", DecoderAttention::kBiased, DecoderRotary::kPlain,
       TextVision::kSections, 10000},
      Custom("inkling2_loop", FeedForward::kRouted),
      {"smollm3", "smollm3", DecoderAttention::kPlain, DecoderRotary::kPlain,
       TextVision::kNone, 10000, SourcePublication::kEos, 131072,
       FeedForward::kDense, true, 4, true},
      Custom("gemma4", FeedForward::kRouted),
      Custom("gpt-oss", FeedForward::kRouted),
      Custom("minicpm3", FeedForward::kDense, DecoderAttention::kLowRank),
      {"muse-glimmer",
       "muse-glimmer",
       DecoderAttention::kHeadNorm,
       DecoderRotary::kPlain,
       TextVision::kNone,
       0,
       SourcePublication::kTextAndTurn,
       131072,
       FeedForward::kDense,
       true,
       4,
       false,
       {nullptr, false, AttentionGate::kPerChannel, true},
       DecoderWindow::kPeriodicNoRope,
       128,
       {1e-8, double(float(0.1961161345243454)), 20}},
      Custom("flint", FeedForward::kRouted),
      Custom("mellum", FeedForward::kRouted),
      Custom("laguna", FeedForward::kRouted),
      {"phi3",
       "phi3",
       DecoderAttention::kPlain,
       DecoderRotary::kLongRope,
       TextVision::kNone,
       0,
       SourcePublication::kTextAndTurn,
       131072,
       FeedForward::kDense,
       true,
       0,
       true,
       {"qkv", true},
       DecoderWindow::kUniform},
      Custom("lfm2"),
      Custom("lfm2moe", FeedForward::kRouted),
      {"spark2_5",
       "spark2_5",
       DecoderAttention::kPlain,
       DecoderRotary::kPlain,
       TextVision::kNone,
       0,
       SourcePublication::kEos,
       262144,
       FeedForward::kDense,
       true,
       0,
       false,
       {"query_key_value", false, AttentionGate::kPerHead, false, true},
       DecoderWindow::kBooleanMap,
       256,
       {0, 1, 0, ArithmeticMode::kCanonicalQ8}},
      Custom("lfm3"),
      Custom("qwen3moe", FeedForward::kRouted),
      Custom("llama"),
      Custom("gemma3"),
      Custom("qwen35"),
      Custom("qwen35moe", FeedForward::kRouted),
      Custom("lfm3-d1"),
      {"qwen3", "qwen3", DecoderAttention::kHeadNorm, DecoderRotary::kYarn,
       TextVision::kNone, 10000},
      {"mistral3", "mistral3", DecoderAttention::kPlain,
       DecoderRotary::kTemperature, TextVision::kNone, 1000000,
       SourcePublication::kEos},
      {"qwen3vl", "qwen3", DecoderAttention::kHeadNorm, DecoderRotary::kPlain,
       TextVision::kInterleavedSections, 10000},
  };
  for (const auto &entry : entries)
    if (family == entry.family)
      return &entry;
  return nullptr;
}
} // namespace hrx::model
namespace hrx::model::internal {
const char *DecoderTensorSuffix(std::string_view role, bool layer,
                                DecoderAttention attention,
                                const ArchitectureSpec *spec) {
  if (!layer) {
    if (spec && spec->rotary == DecoderRotary::kLongRope &&
        role == "rope_factors_short")
      return "rope_factors_short.weight";
    if (spec && spec->rotary == DecoderRotary::kLongRope &&
        role == "rope_factors_long")
      return "rope_factors_long.weight";
    return nullptr;
  }
  if (role == "post_norm")
    return "ffn_norm.weight";
  if (spec && spec->layout.sandwich_norm && role == "attention_post_norm")
    return "post_attention_norm.weight";
  if (spec && spec->layout.sandwich_norm && role == "ffn_post_norm")
    return "post_ffw_norm.weight";
  if (spec && spec->layout.qkv_role && role == spec->layout.qkv_role)
    return "attn_qkv.weight";
  if (spec && spec->layout.fused_ffn && role == "gate_up")
    return "ffn_up.weight";
  if (spec && spec->layout.gate != AttentionGate::kNone &&
      role == "attention_gate")
    return "attn_gate.weight";
  if (attention == DecoderAttention::kBiased && role == "query_bias")
    return "attn_q.bias";
  if (attention == DecoderAttention::kBiased && role == "key_bias")
    return "attn_k.bias";
  if (attention == DecoderAttention::kBiased && role == "value_bias")
    return "attn_v.bias";
  return attention == DecoderAttention::kHeadNorm ? HeadNormTensorSuffix(role)
                                                  : nullptr;
}
const char *OrdinaryTensorSuffix(std::string_view role, bool layer) {
  return DecoderTensorSuffix(role, layer, DecoderAttention::kHeadNorm);
}
void BindDecoderAttentionLayers(const Loader &l, ModelDescriptor &m,
                                DecoderAttention attention,
                                const ArchitectureSpec *spec) {
  const auto layout = spec ? spec->layout : DecoderLayout{};
  for (auto &d : m.layers) {
    d.attention_ordinal = d.index;
    l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "post_norm", {m.embedding_width}, d.index);
    const auto q = Product(m.key_head_width, d.query_heads);
    if (layout.sandwich_norm) {
      l.Bind(m, d.tensors, "attention_post_norm", {m.embedding_width}, d.index);
      l.Bind(m, d.tensors, "ffn_post_norm", {m.embedding_width}, d.index);
    }
    if (layout.qkv_role) {
      const auto kv2 = Product(2, Product(m.key_head_width, d.kv_heads));
      if (q > uint64_t(INT64_MAX) - kv2)
        l.Fail("fused QKV extent overflow");
      l.Bind(m, d.tensors, layout.qkv_role, {m.embedding_width, q + kv2},
             d.index);
      l.Bind(m, d.tensors, "attention_output", {q, m.embedding_width}, d.index);
    } else {
      BindAttention(l, m, d, q);
    }
    if (layout.gate != AttentionGate::kNone)
      l.Bind(m, d.tensors, "attention_gate",
             {m.embedding_width,
              layout.gate == AttentionGate::kPerHead ? d.query_heads : q},
             d.index);
    if (attention == DecoderAttention::kHeadNorm)
      BindHeadNorms(l, m, d);
    if (attention == DecoderAttention::kBiased) {
      const auto kv = Product(m.key_head_width, d.kv_heads);
      l.Bind(m, d.tensors, "query_bias", {q}, d.index);
      l.Bind(m, d.tensors, "key_bias", {kv}, d.index);
      l.Bind(m, d.tensors, "value_bias", {kv}, d.index);
    }
  }
}
void ReadArchitecture(const Loader &l, ModelDescriptor &m,
                      const ArchitectureSpec &spec) {
  if (spec.window == DecoderWindow::kNone)
    l.Unsupported("attention.sliding_window");
  ReadDecoderDimensions(l, m);
  if (spec.rotary == DecoderRotary::kLongRope) {
    m.rope.base = l.Real("rope.freq_base");
    m.rope.original_context = l.Int("rope.scaling.original_context_length");
    m.rope.longrope_amplitude = float(l.Real("rope.scaling.attn_factor"));
    m.rope.scaling_kind = "longrope";
    if (l.String("rope.scaling.type", "longrope") != "longrope" ||
        m.key_head_width != 128 || m.rope.width != 96 ||
        m.rope.original_context != 4096)
      l.Fail("unsupported LongRoPE factor geometry");
  } else {
    if (m.rope.width != m.key_head_width &&
        spec.window != DecoderWindow::kBooleanMap)
      l.Fail("invalid RoPE width");
    ReadRope(l, m, l.Real("rope.freq_base", spec.default_rope_base));
    if (spec.rotary == DecoderRotary::kPlain && m.rope.scaling_kind == "yarn")
      l.Fail("unsupported plain decoder RoPE scaling");
  }
  if (spec.vision != TextVision::kNone)
    ReadVisionLanguageTextFacts(
        l, m, spec.vision == TextVision::kInterleavedSections);
  if (spec.attention != DecoderAttention::kHeadNorm)
    RejectHeadNorms(l, spec.family);
  if (spec.rotary == DecoderRotary::kTemperature) {
    m.attention_temperature_scale =
        l.Real("attention.temperature_scale", 0, false);
    if (m.attention_temperature_scale < 0)
      l.Fail("negative attention temperature scale");
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("rope_freqs") != std::string::npos ||
          t.name.find("rope_factors") != std::string::npos)
        l.Fail("unsupported decoder rotary factor tensor: " + t.name);
  }
  if (spec.output.cap &&
      (l.Real("logit_scale") != spec.output.scale ||
       l.Real("final_logit_softcapping") != spec.output.cap ||
       m.rope.scaling_factor != 1))
    l.Fail("unsupported decoder output scalar policy");
  const auto window = spec.window == DecoderWindow::kNone
                          ? 0
                          : l.Int("attention.sliding_window", 0, false);
  const bool boolean_map = spec.window == DecoderWindow::kBooleanMap;
  const bool periodic = spec.window == DecoderWindow::kPeriodicNoRope;
  const auto *pattern = (boolean_map || periodic)
                            ? l.Field("attention.sliding_window_pattern")
                            : nullptr;
  const bool array = pattern && pattern->source_type == 9;
  if ((boolean_map || periodic) &&
      (!pattern || (boolean_map && !array) ||
       (array && (pattern->element_type != 7 || pattern->elements_omitted ||
                  pattern->element_count != m.layers.size() ||
                  pattern->elements.size() != m.layers.size())) ||
       (!array &&
        l.Int("attention.sliding_window_pattern") != spec.no_rope_interval)))
    l.Fail("invalid decoder per-layer window schedule");
  const auto localbase =
      boolean_map ? l.Real("rope.freq_base_swa") : m.rope.base;
  const auto localwidth =
      boolean_map ? l.Int("rope.dimension_count_swa") : m.rope.width;
  if (localwidth > m.key_head_width || localwidth % 2)
    l.Fail("invalid local RoPE width");
  BindGlobals(l, m);
  if (spec.rotary == DecoderRotary::kLongRope)
    for (const char *role : {"rope_factors_short", "rope_factors_long"})
      l.Bind(m, m.globals, role, {m.rope.width / 2});
  BindDecoderAttentionLayers(l, m, spec.attention, &spec);
  for (auto &d : m.layers) {
    const bool scheduled =
        !spec.no_rope_interval || (d.index + 1) % spec.no_rope_interval != 0;
    bool local = periodic && scheduled;
    if (array) {
      const auto *flag = std::get_if<bool>(&pattern->elements[d.index]);
      if (!flag || (periodic && *flag != scheduled))
        l.Fail("invalid decoder window flag");
      local = *flag;
    }
    if (local && !window)
      l.Fail("local layer requires positive sliding window");
    d.attention_window =
        (local || spec.window == DecoderWindow::kUniform) ? window : 0;
    d.rope_base = local ? localbase : m.rope.base;
    d.rope_enabled = scheduled;
    if (spec.no_rope_interval || boolean_map)
      d.rope_width = scheduled ? (local ? localwidth : m.rope.width) : 0;
    if (spec.layout.fused_ffn) {
      l.Bind(m, d.tensors, "gate_up",
             {m.embedding_width, Product(2, d.feed_forward_width)}, d.index);
      l.Bind(m, d.tensors, "ffn_down",
             {d.feed_forward_width, m.embedding_width}, d.index);
    } else {
      BindFeedForward(l, m, d);
    }
  }
  for (const auto &t : l.catalog.tensors) {
    if (spec.layout.sandwich_norm && t.name.find(".bias") != std::string::npos)
      l.Fail("unsupported decoder bias tensor: " + t.name);
    if (spec.layout.qkv_role && spec.layout.gate == AttentionGate::kPerHead &&
        (t.name.find(".attn_q.weight") != std::string::npos ||
         t.name.find(".attn_k.weight") != std::string::npos ||
         t.name.find(".attn_v.weight") != std::string::npos ||
         t.name.find(".post_attention_norm.weight") != std::string::npos ||
         t.name.find(".post_ffw_norm.weight") != std::string::npos))
      l.Fail("unsupported fused decoder tensor role: " + t.name);
  }
}
} // namespace hrx::model::internal
