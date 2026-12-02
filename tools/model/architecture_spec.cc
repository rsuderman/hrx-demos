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
      Custom("smollm3"),
      Custom("gemma4", FeedForward::kRouted),
      Custom("gpt-oss", FeedForward::kRouted),
      Custom("minicpm3", FeedForward::kDense, DecoderAttention::kLowRank),
      Custom("muse-glimmer"),
      Custom("flint", FeedForward::kRouted),
      Custom("mellum", FeedForward::kRouted),
      Custom("laguna", FeedForward::kRouted),
      Custom("phi3"),
      Custom("lfm2"),
      Custom("lfm2moe", FeedForward::kRouted),
      Custom("spark2_5"),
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
                                DecoderAttention attention) {
  if (!layer)
    return nullptr;
  if (role == "post_norm")
    return "ffn_norm.weight";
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
                                DecoderAttention attention) {
  for (auto &d : m.layers) {
    d.attention_ordinal = d.index;
    l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "post_norm", {m.embedding_width}, d.index);
    const auto q = Product(m.key_head_width, d.query_heads);
    BindAttention(l, m, d, q);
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
  l.Unsupported("attention.sliding_window");
  ReadDecoderDimensions(l, m);
  if (m.rope.width != m.key_head_width)
    l.Fail("invalid RoPE width");
  ReadRope(l, m, l.Real("rope.freq_base", spec.default_rope_base));
  if (spec.rotary == DecoderRotary::kPlain && m.rope.scaling_kind == "yarn")
    l.Fail("unsupported plain decoder RoPE scaling");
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
  BindGlobals(l, m);
  BindDecoderAttentionLayers(l, m, spec.attention);
  for (auto &d : m.layers)
    BindFeedForward(l, m, d);
}
} // namespace hrx::model::internal
