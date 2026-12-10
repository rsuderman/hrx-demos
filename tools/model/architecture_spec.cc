// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architecture_spec.h"
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/architectures/qwen35moe_capabilities.h"
#include <limits>
namespace hrx::model {
namespace {
constexpr AttentionSpec kBiasedAttention{AttentionGeometry::kOrdinary, true};
constexpr AttentionSpec kHeadNormalizedAttention{AttentionGeometry::kOrdinary,
                                                 false, true};

constexpr ArchitectureSpec LoopDecoder() {
  ArchitectureSpec s{"inkling2_loop",       "inkling2_loop",   {},
                     DecoderRotary::kPlain, TextVision::kNone, std::nullopt};
  s.publication = SourcePublication::kEos;
  s.context_limit = 4096;
  s.ffn = FeedForward::kRouted;
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  s.mixer.repeated_loop = true;
  s.layout.norm.epsilon = 1e-6;
  s.mixer.require_all_tensors = true;
  s.raw_publication = true;
  return s;
}
constexpr ArchitectureSpec
ShortConvDecoder(const char *family, const char *backbone, uint32_t taps,
                 uint64_t context, FeedForward ffn = FeedForward::kDense) {
  ArchitectureSpec s{family,
                     backbone,
                     kHeadNormalizedAttention,
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     std::nullopt};
  s.context_limit = context;
  s.ffn = ffn;
  s.layout.norm.post_role = "ffn_norm";
  s.geometry = taps == 3
                   ? DecoderGeometry{2048, 2048, 64, 0, 262144, 128, 2048}
                   : DecoderGeometry{1024, 1024, 128, 0, 262144, 128, 8192};
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  s.mixer = {taps, taps == 7, taps == 3, taps == 7};
  if (taps == 3)
    s.layout.norm.output_suffix = "token_embd_norm.weight";
  else {
    s.layout.norm.sandwich = true;
    s.layout.gate = AttentionGate::kPerHead;
    s.window.pattern = WindowPattern::kLayerMap;
    s.rope_schedule.layers = LayerRope::kLocalBase;
    s.required_window = true;
  }
  if (ffn == FeedForward::kRouted) {
    s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop4};
    s.expert_correction_role = "expert_correction_bias";
  }
  return s;
}
constexpr ArchitectureSpec DecisionDecoder() {
  auto s = ShortConvDecoder("lfm3-d1", "lfm3-d1", 7, 512);
  s.publication = SourcePublication::kHostManaged;
  return s;
}
constexpr ArchitectureSpec RawPublication(ArchitectureSpec s) {
  s.raw_publication = true;
  return s;
}
constexpr ArchitectureSpec Glm4Decoder() {
  ArchitectureSpec s{"glm4",
                     "glm4",
                     kBiasedAttention,
                     DecoderRotary::kAdjacent,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.rope_schedule.layers = LayerRope::kFixedPartial;
  s.layout.fused_ffn = true;
  s.layout.norm.sandwich = true;
  s.auxiliary_tail = true;
  return s;
}
constexpr ArchitectureSpec Glm4MoeDecoder() {
  auto s = Glm4Decoder();
  s.family = "glm4moe";
  s.backbone = "glm4moe";
  s.rotary = DecoderRotary::kPlain;
  s.ffn = FeedForward::kRouted;
  s.layout.fused_ffn = false;
  s.layout.norm.sandwich = false;
  s.layout.norm.post_suffix = "post_attention_norm.weight";
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8, 1.0,
               true, true};
  s.shared_experts = true;
  s.required_routing_metadata = true;
  s.expert_correction_role = "expert_correction_bias";
  return s;
}
constexpr ArchitectureSpec Step35Decoder() {
  ArchitectureSpec s{"step35",
                     "step35",
                     kHeadNormalizedAttention,
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     5000000};
  s.ffn = FeedForward::kRouted;
  s.rope_schedule.layers = LayerRope::kFactoredPartial;
  s.window.pattern = WindowPattern::kLayerMap;
  s.layout.gate = AttentionGate::kPerHead;
  s.geometry = {4096, 256, 128, 0, 262144, 128, 4096};
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8, 3.0};
  s.routing.swiglu_limits = true;
  s.shared_experts = true;
  s.required_window = true;
  s.untied_output_required = true;
  s.expert_correction_role = "expert_correction_bias";
  s.mixer.required_frequencies = true;
  s.auxiliary_tail = true;
  return s;
}
constexpr ArchitectureSpec Llama4ScoutDecoder() {
  ArchitectureSpec s{"llama4",          "llama4", {}, DecoderRotary::kAdjacent,
                     TextVision::kNone, 500000};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.window = {WindowPattern::kRopeEnabled, 4};
  s.rope_schedule.disabled_every = 4;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kPreweightedTop1, 1.0,
               false, true};
  s.shared_experts = true;
  s.mixer.required_frequencies = true;
  return s;
}
constexpr ArchitectureSpec PaddedDecoder() {
  ArchitectureSpec s{"gemma4",
                     "gemma4",
                     {AttentionGeometry::kMixedWidth, false, true},
                     DecoderRotary::kYarn,
                     TextVision::kNone,
                     std::nullopt};
  s.ffn = FeedForward::kRouted;
  s.layout.norm.sandwich = true;
  s.layout.norm.post_role = "ffn_norm";
  s.mixer.require_all_tensors = true;
  s.sqrt_embedding = true;
  s.raw_publication = true;
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  return s;
}
constexpr ArchitectureSpec GemmaDecoder(const char *family, bool sandwich) {
  ArchitectureSpec s{
      family, "gemma", {}, DecoderRotary::kPlain, TextVision::kNone, 10000};
  s.publication = SourcePublication::kEosAndTurn;
  s.tied_output_required = true;
  s.layout.norm.sandwich = sandwich;
  s.window = sandwich ? WindowSchedule{WindowPattern::kLayerMap, 2, true}
                      : WindowSchedule{};
  s.rope_schedule.layers = LayerRope::kLocalBase;
  s.geometry = {128, 256, 256, 128, 262208, 32};
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  s.sqrt_embedding = true;
  return s;
}

constexpr ArchitectureSpec Gemma3nDecoder() {
  auto s = PaddedDecoder();
  s.family = "gemma3n";
  s.backbone = "gemma3n";
  s.ffn = FeedForward::kDense;
  return s;
}
constexpr ArchitectureSpec ClassicLayerNormDecoder(const char *family,
                                                   FfnActivation activation,
                                                   bool bias) {
  ArchitectureSpec s{family,
                     family,
                     bias ? kBiasedAttention : AttentionSpec{},
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.layout.norm.affine_layer_norm = true;
  s.layout.ffn_activation = activation;
  s.layout.ffn_bias = bias;
  s.layout.output_bias = bias;
  s.mixer.require_all_tensors = true;
  return s;
}
constexpr ArchitectureSpec ExaoneDecoder(const char *family, bool postnorm) {
  ArchitectureSpec s{family,
                     family,
                     postnorm ? kHeadNormalizedAttention : AttentionSpec{},
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     1000000};
  s.publication = SourcePublication::kEos;
  s.mixer.optional_neox_frequencies = true;
  s.layout.norm.post_only = postnorm;
  s.auxiliary_tail = postnorm;
  if (postnorm) {
    s.geometry.head_width = 64;
    s.geometry.layer_limit = 63;
  } else {
    s.geometry.alternate_head_width = 80;
  }
  return s;
}
constexpr ArchitectureSpec SeedOssDecoder() {
  ArchitectureSpec s{"seed_oss",        "seed_oss",
                     kBiasedAttention,  DecoderRotary::kPlain,
                     TextVision::kNone, 10000000};
  s.publication = SourcePublication::kEos;
  s.layout.norm.post_suffix = "post_attention_norm.weight";
  return s;
}
constexpr ArchitectureSpec ClassicSharedMoe(const char *family, bool gated) {
  ArchitectureSpec s{family,
                     family,
                     gated ? kBiasedAttention : AttentionSpec{},
                     gated ? DecoderRotary::kPlain : DecoderRotary::kAdjacent,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.routing = {RoutingScore::kSoftmax, gated ? RoutingDispatch::kGatedShared
                                             : RoutingDispatch::kRmsRouted};
  s.routing.use_full_softmax_probabilities = true;
  s.routing.shared_decoder = true;
  s.routing.shared_width_from_count = !gated;
  s.shared_experts = true;
  s.untied_output_required = gated;
  return s;
}
constexpr ArchitectureSpec HunyuanMoeDecoder() {
  auto s = ClassicSharedMoe("hunyuan-moe", false);
  s.rotary = DecoderRotary::kPlain;
  s.attention = kHeadNormalizedAttention;
  s.attention.post_rotary_norm = true;
  s.routing.use_full_softmax_probabilities = false;
  s.routing.implicit_selected_normalization = true;
  s.mixer.require_all_tensors = true;
  return s;
}
constexpr ArchitectureSpec ErnieDecoder() {
  ArchitectureSpec s{
      "ernie4_5",        "ernie4_5", {}, DecoderRotary::kAdjacent,
      TextVision::kNone, 10000};
  s.mixer.layer_adjacent_rope = true;
  s.mixer.require_all_tensors = true;
  s.publication = SourcePublication::kEos;
  return s;
}
constexpr ArchitectureSpec AsymmetricWindowMoeDecoder() {
  ArchitectureSpec s{"mimo2",
                     "mimo2",
                     {AttentionGeometry::kAsymmetric},
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     5000000};
  s.ffn = FeedForward::kRouted;
  s.rope_schedule.layers = LayerRope::kFixedPartial;
  s.window.pattern = WindowPattern::kIntegerLayerMap;
  s.layout.attention_sink = true;
  s.geometry.head_width = 192;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8, 1};
  s.routing.allow_trivial_groups = true;
  s.routing.shared_decoder = true;
  s.routing.default_dense_layers = 1;
  s.required_window = true;
  s.untied_output_required = true;
  s.expert_correction_role = "expert_correction_bias";
  s.auxiliary_tail = true;
  s.mixer.require_all_tensors = true;
  return s;
}
constexpr ArchitectureSpec BailingDecoder() {
  auto s = ClassicSharedMoe("bailingmoe", false);
  s.routing.use_full_softmax_probabilities = false;
  s.mixer.layer_adjacent_rope = true;
  s.mixer.require_all_tensors = true;
  return s;
}
constexpr ArchitectureSpec BailingMoe2Decoder() {
  auto s = ClassicSharedMoe("bailingmoe2", false);
  s.rotary = DecoderRotary::kPlain;
  s.rope_schedule.layers = LayerRope::kFixedPartial;
  s.attention = kHeadNormalizedAttention;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8};
  s.routing.shared_decoder = true;
  s.routing.shared_width_from_count = true;
  s.routing.expert_groups = 8;
  s.routing.selected_groups = 4;
  s.layout.qkv_role = "query_key_value";
  s.expert_correction_role = "expert_correction_bias";
  s.required_routing_metadata = true;
  s.untied_output_required = true;
  s.mixer.require_all_tensors = true;
  s.auxiliary_tail = true;
  return s;
}
constexpr ArchitectureSpec ErnieMoeDecoder() {
  auto s = ClassicSharedMoe("ernie4_5-moe", false);
  s.routing.score = RoutingScore::kSoftmax;
  s.routing.dispatch = RoutingDispatch::kCorrectedTop8;
  s.routing.corrected_scale = 1;
  s.routing.use_full_softmax_probabilities = false;
  s.routing.shared_width_from_count = false;
  s.expert_correction_role = "expert_correction_bias";
  s.mixer.layer_adjacent_rope = true;
  s.mixer.require_all_tensors = true;
  return s;
}
constexpr ArchitectureSpec DotsDecoder() {
  ArchitectureSpec s{"dots1",
                     "dots1",
                     kHeadNormalizedAttention,
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8};
  s.routing.shared_decoder = true;
  s.routing.shared_width_from_count = true;
  s.shared_experts = true;
  s.expert_correction_role = "expert_correction_bias";
  s.mixer.require_all_tensors = true;
  return s;
}
constexpr ArchitectureSpec GatedDeltaDecoder(const char *family, bool routed) {
  ArchitectureSpec s{family,
                     family,
                     kHeadNormalizedAttention,
                     DecoderRotary::kYarn,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kHostManaged;
  s.mixer.gated_delta = true;
  s.layout.norm.post_suffix = "post_attention_norm.weight";
  if (routed) {
    s.ffn = FeedForward::kRouted;
    s.routing = {RoutingScore::kSoftmax, RoutingDispatch::kGatedShared};
    s.shared_experts = true;
    s.feed_forward_key = "expert_shared_feed_forward_length";
  }
  return s;
}
constexpr ArchitectureSpec Qwen3NextDecoder() {
  auto s = GatedDeltaDecoder("qwen3next", true);
  s.rotary = DecoderRotary::kPlain;
  s.mixer.grouped_gdn_inputs = true;
  return s;
}
constexpr ArchitectureSpec Qwen4ExpDecoder() {
  auto s = GatedDeltaDecoder("qwen4exp", true);
  s.context_limit = 262144;
  return s;
}
} // namespace
const AllowedFormats &RoutingSpec::ExpertFormats() const {
  // The selected-expert operations publish separate gate/up and down format
  // domains. The MXFP4 route reads a separate fixed-format expert view.
  static constexpr AllowedFormats selected{{12, 13, 14, 8}, {12, 13, 14, 8, 6}};
  static constexpr AllowedFormats selected_classic_down{{12, 13, 14, 8},
                                                        {12, 13, 14, 8, 6, 2}};
  static constexpr AllowedFormats mxfp4{{39}, {39}};
  if (dispatch == RoutingDispatch::kCorrectedTop8 && allow_trivial_groups)
    return selected_classic_down;
  return dispatch == RoutingDispatch::kMxfp4 ? mxfp4 : selected;
}
const ArchitectureSpec *FindArchitectureSpec(std::string_view family) {
  static constexpr ArchitectureSpec entries[] = {
      {"qwen2", "qwen2", kBiasedAttention, DecoderRotary::kPlain,
       TextVision::kNone, 10000},
      {"qwen2vl", "qwen2", kBiasedAttention, DecoderRotary::kPlain,
       TextVision::kSections, 10000},
      LoopDecoder(),
      Glm4Decoder(),
      Glm4MoeDecoder(),
      Step35Decoder(),
      Llama4ScoutDecoder(),
      {"smollm3",
       "smollm3",
       {},
       DecoderRotary::kPlain,
       TextVision::kNone,
       10000,
       SourcePublication::kEos,
       131072,
       FeedForward::kDense,
       {LayerRope::kGlobal, 4},
       true},
      [] {
        ArchitectureSpec s{
            "granite",         "granite", {}, DecoderRotary::kAdjacent,
            TextVision::kNone, 10000};
        s.checkpoint_scales = true;
        return s;
      }(),
      [] {
        ArchitectureSpec s{"minimax-m2",          "minimax-m2",      {},
                           DecoderRotary::kPlain, TextVision::kNone, 5000000};
        s.attention.projection_norm = true;
        s.rope_schedule.layers = LayerRope::kFixedPartial;
        s.ffn = FeedForward::kRouted;
        s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8,
                     1.0};
        s.routing.width_from_feed_forward = true;
        s.expert_correction_role = "expert_correction_bias";
        s.untied_output_required = true;
        return s;
      }(),
      [] {
        ArchitectureSpec s{
            "olmo2",           "olmo2", {}, DecoderRotary::kPlain,
            TextVision::kNone, 10000};
        s.attention.projection_norm = true;
        s.layout.norm.post_only = true;
        s.untied_output_required = true;
        return s;
      }(),
      [] {
        ArchitectureSpec s{
            "olmoe",           "olmoe", {}, DecoderRotary::kPlain,
            TextVision::kNone, 10000};
        s.attention.projection_norm = true;
        s.ffn = FeedForward::kRouted;
        s.routing = {RoutingScore::kSoftmax, RoutingDispatch::kRmsRouted};
        s.routing.use_full_softmax_probabilities = true;
        s.routing.width_from_feed_forward = true;
        s.untied_output_required = true;
        return s;
      }(),
      [] {
        ArchitectureSpec s{
            "command-r",       "command-r", {}, DecoderRotary::kAdjacent,
            TextVision::kNone, 10000};
        s.layout.norm.centered_shared_input = true;
        s.tied_output_required = true;
        return s;
      }(),
      [] {
        ArchitectureSpec s{
            "cohere2",         "cohere2", {}, DecoderRotary::kAdjacent,
            TextVision::kNone, 50000};
        s.layout.norm.centered_shared_input = true;
        s.tied_output_required = true;
        s.window = {WindowPattern::kRopeEnabled, 4, true};
        s.rope_schedule = {LayerRope::kGlobal, 4};
        s.required_window = true;
        return s;
      }(),
      PaddedDecoder(),
      GemmaDecoder("gemma", false),
      GemmaDecoder("gemma2", true),
      Gemma3nDecoder(),
      {"gpt-oss",
       "gpt-oss",
       kBiasedAttention,
       DecoderRotary::kYarn,
       TextVision::kNone,
       std::nullopt,
       SourcePublication::kThreeStops,
       131072,
       FeedForward::kRouted,
       {},
       false,
       {nullptr,
        false,
        AttentionGate::kNone,
        {false, "post_attention_norm.weight"},
        false,
        true,
        true},
       {WindowPattern::kAlternating, 2},
       {128, 32, 64, 0, 262144},
       {},
       {RoutingScore::kSelectedLogits, RoutingDispatch::kMxfp4},
       false,
       true,
       false,
       false,
       true},
      RawPublication({"minicpm3",
                      "minicpm3",
                      {AttentionGeometry::kLowRank},
                      DecoderRotary::kYarn,
                      TextVision::kNone,
                      10000,
                      SourcePublication::kEos,
                      32768,
                      FeedForward::kDense,
                      {},
                      true,
                      {},
                      {WindowPattern::kUniform},
                      {2560, 2560, 128, 0, 262144, 128, 2560}}),
      {"muse-glimmer",
       "muse-glimmer",
       kHeadNormalizedAttention,
       DecoderRotary::kPlain,
       TextVision::kNone,
       0,
       SourcePublication::kTextAndTurn,
       131072,
       FeedForward::kDense,
       {LayerRope::kGlobal, 4},
       false,
       {nullptr, false, AttentionGate::kPerChannel, {true}},
       {WindowPattern::kRopeEnabled},
       {},
       {1e-8, double(float(0.1961161345243454)), 20}},
      {"flint",
       "flint",
       kHeadNormalizedAttention,
       DecoderRotary::kPlain,
       TextVision::kNone,
       std::nullopt,
       SourcePublication::kEos,
       262144,
       FeedForward::kRouted,
       {LayerRope::kIndependent},
       false,
       {nullptr, false, AttentionGate::kNone, {}, false, true},
       {WindowPattern::kLayerMap},
       {128, 32, 128, 0, 262144},
       {},
       {RoutingScore::kSigmoid, RoutingDispatch::kEncoded},
       true,
       false,
       false,
       true,
       true},
      {"mellum",
       "mellum",
       kHeadNormalizedAttention,
       DecoderRotary::kYarn,
       TextVision::kNone,
       std::nullopt,
       SourcePublication::kTextAndTurn,
       131072,
       FeedForward::kRouted,
       {LayerRope::kLocalBase},
       false,
       {},
       {WindowPattern::kLayerMap},
       {128, 32, 128, 0, 262144},
       {0, 1, 0, ArithmeticMode::kCompatibleQ8},
       {RoutingScore::kSoftmax, RoutingDispatch::kDirect},
       false,
       false,
       false,
       false,
       true,
       true},
      {"laguna",
       "laguna",
       kHeadNormalizedAttention,
       DecoderRotary::kYarn,
       TextVision::kNone,
       std::nullopt,
       SourcePublication::kTextAndTurn,
       262144,
       FeedForward::kRouted,
       {LayerRope::kPartial},
       false,
       {nullptr, false, AttentionGate::kPerHead},
       {WindowPattern::kPeriodic, 4},
       {2048, 256, 128, 0, 262144, 128, 3072},
       {},
       {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8},
       true,
       false,
       false,
       true,
       true,
       true,
       "expert_bias"},
      {"phi3",
       "phi3",
       {},
       DecoderRotary::kLongRope,
       TextVision::kNone,
       0,
       SourcePublication::kTextAndTurn,
       131072,
       FeedForward::kDense,
       {},
       true,
       {"qkv", true},
       {WindowPattern::kUniform}},
      ShortConvDecoder("lfm2", "lfm2", 3, 128000),
      ShortConvDecoder("lfm2moe", "lfm2moe", 3, 131072, FeedForward::kRouted),
      {"spark2_5",
       "spark2_5",
       {},
       DecoderRotary::kPlain,
       TextVision::kNone,
       0,
       SourcePublication::kEos,
       262144,
       FeedForward::kDense,
       {LayerRope::kLocalWidth},
       false,
       {"query_key_value", false, AttentionGate::kPerHead, {}, true},
       {WindowPattern::kLayerMap},
       {128, 32, 256},
       {0, 1, 0, ArithmeticMode::kCanonicalQ8}},
      ShortConvDecoder("lfm3", "lfm3", 7, 262144),
      {"qwen3moe",
       "qwen3moe",
       kHeadNormalizedAttention,
       DecoderRotary::kPlain,
       TextVision::kNone,
       10000,
       SourcePublication::kTextAndTurn,
       262144,
       FeedForward::kRouted,
       {},
       false,
       {},
       {},
       {128, 32, 128, 0, 262144},
       {},
       {RoutingScore::kSoftmax, RoutingDispatch::kRmsRouted},
       false,
       false},
      {"llama",
       "llama",
       {},
       DecoderRotary::kAdjacent,
       TextVision::kNone,
       10000,
       SourcePublication::kThreeStops,
       131072,
       FeedForward::kDense,
       {},
       false,
       {},
       {},
       {1024, 256, 128, 64, 262144}},
      {"gemma3",
       "gemma3",
       kHeadNormalizedAttention,
       DecoderRotary::kPlain,
       TextVision::kNone,
       std::nullopt,
       SourcePublication::kEosAndTurn,
       262144,
       FeedForward::kDense,
       {LayerRope::kLocalBase},
       true,
       {nullptr, false, AttentionGate::kNone, {true}},
       {WindowPattern::kPeriodic, 6},
       {128, 128, 256, 0, 262208, 32},
       {0, 1, 0, ArithmeticMode::kCanonicalQ8},
       {},
       false,
       false,
       true},
      [] {
        auto s = ClassicLayerNormDecoder("falcon", FfnActivation::kGelu, false);
        s.geometry.head_width = 64;
        s.layout.norm.centered_shared_input = true;
        s.layout.qkv_role = "query_key_value";
        s.mixer.optional_neox_frequencies = true;
        return s;
      }(),
      [] {
        auto s = ClassicLayerNormDecoder("phi2", FfnActivation::kGelu, true);
        s.attention.qkv_bias = false;
        s.attention.query_prescale = true;
        s.geometry.head_width = 80;
        s.layout.norm.centered_shared_input = true;
        s.layout.qkv_role = "query_key_value";
        s.layout.fused_qkv_bias = s.layout.vocabulary_bias = true;
        s.rope_schedule = {LayerRope::kFixedPartial, 0, 32};
        return s;
      }(),
      ClassicLayerNormDecoder("starcoder2", FfnActivation::kGelu, true),
      [] {
        auto s = ClassicLayerNormDecoder("nemotron",
                                         FfnActivation::kReluSquared, false);
        s.rope_schedule.layers = LayerRope::kFixedPartial;
        return s;
      }(),
      SeedOssDecoder(),
      ExaoneDecoder("exaone", false),
      ExaoneDecoder("exaone4", true),
      [] {
        ArchitectureSpec s{
            "internlm2",       "llama", {}, DecoderRotary::kAdjacent,
            TextVision::kNone, 10000};
        s.publication = SourcePublication::kEos;
        s.untied_output_required = true;
        return s;
      }(),
      ClassicSharedMoe("qwen2moe", true),
      ClassicSharedMoe("deepseek", false),
      HunyuanMoeDecoder(),
      ErnieDecoder(),
      BailingDecoder(),
      BailingMoe2Decoder(),
      AsymmetricWindowMoeDecoder(),
      ErnieMoeDecoder(),
      DotsDecoder(),
      GatedDeltaDecoder("qwen35", false),
      GatedDeltaDecoder("qwen35moe", true),
      Qwen3NextDecoder(),
      Qwen4ExpDecoder(),
      DecisionDecoder(),
      {"qwen3", "qwen3", kHeadNormalizedAttention, DecoderRotary::kYarn,
       TextVision::kNone, 10000},
      {"mistral3",
       "mistral3",
       {},
       DecoderRotary::kTemperature,
       TextVision::kNone,
       1000000,
       SourcePublication::kEos},
      {"qwen3vl", "qwen3", kHeadNormalizedAttention, DecoderRotary::kPlain,
       TextVision::kInterleavedSections, 10000},
      {"qwen3vlmoe",
       "qwen3moe",
       kHeadNormalizedAttention,
       DecoderRotary::kPlain,
       TextVision::kInterleavedSections,
       5000000,
       SourcePublication::kTextAndTurn,
       262144,
       FeedForward::kRouted,
       {},
       false,
       {},
       {},
       {128, 32, 128, 0, 262144},
       {},
       {RoutingScore::kSoftmax, RoutingDispatch::kRmsRouted}},
  };
  for (const auto &entry : entries)
    if (family == entry.family)
      return &entry;
  return nullptr;
}
ArchitectureSpec DecoderSpecForLayers(const ArchitectureSpec &architecture,
                                      uint64_t layers) {
  auto spec = architecture;
  if (std::string_view(spec.family) == "exaone4" && layers == 64) {
    spec.geometry.head_width = 128;
    spec.geometry.layer_limit = 64;
    spec.window = {WindowPattern::kRopeMap, 4, true, 4096};
  }
  return spec;
}
} // namespace hrx::model
namespace hrx::model::internal {
const char *DecoderTensorSuffix(std::string_view role, bool layer,
                                AttentionSpec attention,
                                const ArchitectureSpec *spec) {
  if (spec && spec->mixer.repeated_loop)
    return LoopTensorSuffix(role, layer);
  if (spec && spec->attention.geometry == AttentionGeometry::kMixedWidth)
    if (const auto *suffix = PaddedTensorSuffix(role, layer))
      return suffix;
  if (spec && spec->mixer.gated_delta)
    if (const auto *suffix = GatedDeltaTensorSuffix(role, layer))
      return suffix;
  if (!layer) {
    if (spec && spec->layout.vocabulary_bias && role == "vocabulary_bias")
      return "output.bias";
    if (spec && spec->layout.norm.affine_layer_norm &&
        role == "output_norm_bias")
      return "output_norm.bias";
    if (spec && role == "output_norm" && spec->layout.norm.output_suffix)
      return spec->layout.norm.output_suffix;
    if (spec &&
        (spec->rotary == DecoderRotary::kAdjacent ||
         spec->mixer.required_frequencies ||
         spec->mixer.optional_neox_frequencies) &&
        role == "rope_frequencies")
      return "rope_freqs.weight";
    if (spec &&
        (spec->rotary == DecoderRotary::kLongRope ||
         attention.geometry == AttentionGeometry::kLowRank) &&
        role == "rope_factors_short")
      return "rope_factors_short.weight";
    if (spec &&
        (spec->rotary == DecoderRotary::kLongRope ||
         attention.geometry == AttentionGeometry::kLowRank) &&
        role == "rope_factors_long")
      return "rope_factors_long.weight";
    return nullptr;
  }
  if (spec && spec->mixer.shortconv_taps) {
    if (role == "convolution")
      return "shortconv.conv.weight";
    if (role == "convolution_input")
      return "shortconv.in_proj.weight";
    if (role == "convolution_output")
      return "shortconv.out_proj.weight";
  }
  if (attention.geometry == AttentionGeometry::kLowRank) {
    if (role == "query_a")
      return "attn_q_a.weight";
    if (role == "query_a_norm")
      return "attn_q_a_norm.weight";
    if (role == "query_b")
      return "attn_q_b.weight";
    if (role == "kv_a")
      return "attn_kv_a_mqa.weight";
    if (role == "kv_a_norm")
      return "attn_kv_a_norm.weight";
    if (role == "kv_b")
      return "attn_kv_b.weight";
  }
  if (role == (spec ? spec->layout.norm.post_role : "post_norm"))
    return spec ? spec->layout.norm.post_suffix : "ffn_norm.weight";
  if (spec && spec->layout.norm.affine_layer_norm) {
    if (role == "input_norm_bias")
      return "attn_norm.bias";
    if (role == "post_norm_bias")
      return "ffn_norm.bias";
  }
  if (spec && spec->layout.ffn_bias) {
    if (role == "ffn_up_bias")
      return "ffn_up.bias";
    if (role == "ffn_down_bias")
      return "ffn_down.bias";
  }
  if (spec && spec->layout.attention_sink && role == "attention_sink")
    return "attn_sinks.weight";
  if (spec && spec->layout.fused_qkv_bias && role == "fused_qkv_bias")
    return "attn_qkv.bias";
  if (spec && spec->layout.output_bias && role == "attention_output_bias")
    return "attn_output.bias";
  if (spec && spec->ffn == FeedForward::kRouted) {
    if (spec->routing.dispatch == RoutingDispatch::kGatedShared &&
        role == "shared_router")
      return "ffn_gate_inp_shexp.weight";
    if (spec->expert_correction_role && role == spec->expert_correction_role)
      return "exp_probs_b.bias";
    if (const auto *suffix = RoutedExpertWeightSuffix(role))
      return suffix;
    if (role == "shared_gate")
      return "ffn_gate_shexp.weight";
    if (role == "shared_up")
      return "ffn_up_shexp.weight";
    if (role == "shared_down")
      return "ffn_down_shexp.weight";
    if (role == "expert_router_bias")
      return "ffn_gate_inp.bias";
    if (role == "expert_gate_bias")
      return "ffn_gate_exps.bias";
    if (role == "expert_up_bias")
      return "ffn_up_exps.bias";
    if (role == "expert_down_bias")
      return "ffn_down_exps.bias";
  }
  if (spec && spec->layout.norm.HasPostBranchNorms() &&
      role == "attention_post_norm")
    return "post_attention_norm.weight";
  if (spec && spec->layout.norm.HasPostBranchNorms() && role == "ffn_post_norm")
    return "post_ffw_norm.weight";
  if (spec && spec->layout.qkv_role && role == spec->layout.qkv_role)
    return "attn_qkv.weight";
  if (spec && spec->layout.fused_ffn && role == "gate_up")
    return "ffn_up.weight";
  if (spec && spec->layout.gate != AttentionGate::kNone &&
      role == "attention_gate")
    return "attn_gate.weight";
  if (attention.qkv_bias && role == "query_bias")
    return "attn_q.bias";
  if (attention.qkv_bias && role == "key_bias")
    return "attn_k.bias";
  if (attention.qkv_bias && role == "value_bias")
    return "attn_v.bias";
  return attention.head_norm || attention.projection_norm
             ? HeadNormTensorSuffix(role)
             : nullptr;
}
const char *OrdinaryTensorSuffix(std::string_view role, bool layer) {
  return DecoderTensorSuffix(role, layer, kHeadNormalizedAttention);
}
void BindDecoderAttentionLayers(const Loader &l, ModelDescriptor &m,
                                AttentionSpec attention,
                                const ArchitectureSpec *spec) {
  const auto layout = spec ? spec->layout : DecoderLayout{};
  const auto taps = spec ? spec->mixer.shortconv_taps : 0;
  uint32_t attention_count = 0, convolution_count = 0, recurrent_count = 0;
  for (auto &d : m.layers) {
    if (!layout.norm.post_only) {
      l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
      if (layout.norm.affine_layer_norm) {
        l.Bind(m, d.tensors, "input_norm_bias", {m.embedding_width}, d.index);
        if (!layout.norm.centered_shared_input)
          l.Bind(m, d.tensors, "post_norm_bias", {m.embedding_width}, d.index);
      }
      if (attention.geometry != AttentionGeometry::kLowRank &&
          !layout.norm.centered_shared_input)
        l.Bind(m, d.tensors, layout.norm.post_role, {m.embedding_width},
               d.index);
    }
    if (layout.norm.HasPostBranchNorms()) {
      l.Bind(m, d.tensors, "attention_post_norm", {m.embedding_width}, d.index);
      l.Bind(m, d.tensors, "ffn_post_norm", {m.embedding_width}, d.index);
    }
    if (taps && !d.kv_heads) {
      d.kind = LayerKind::kShortConvolution;
      d.convolution_ordinal = convolution_count++;
      l.Bind(m, d.tensors, "convolution",
             {m.short_convolution->kernel, m.embedding_width}, d.index);
      l.Bind(m, d.tensors, "convolution_input",
             {m.embedding_width, Product(m.embedding_width, 3)}, d.index);
      l.Bind(m, d.tensors, "convolution_output",
             {m.embedding_width, m.embedding_width}, d.index);
      continue;
    }
    if (spec && spec->mixer.gated_delta &&
        d.kind == LayerKind::kGatedDeltaNet) {
      d.recurrent_ordinal = recurrent_count++;
      BindGatedDeltaLayer(l, m, d, spec->mixer.grouped_gdn_inputs);
      continue;
    }
    d.attention_ordinal = attention_count++;
    const auto head = d.key_head_width ? d.key_head_width : m.key_head_width;
    const auto q = Product(head, d.query_heads);
    if (layout.norm.centered_shared_input && q != m.embedding_width)
      l.Fail("centered parallel decoder requires model-width queries");
    if (attention.geometry == AttentionGeometry::kLowRank) {
      const auto qa = m.low_rank_attention->query_rank,
                 kv = m.low_rank_attention->kv_rank;
      l.Bind(m, d.tensors, "query_a", {m.embedding_width, qa}, d.index);
      l.Bind(m, d.tensors, "query_a_norm", {qa}, d.index);
      l.Bind(m, d.tensors, "query_b", {qa, q}, d.index);
      l.Bind(m, d.tensors, "kv_a", {m.embedding_width, kv + m.rope.width},
             d.index);
      l.Bind(m, d.tensors, "kv_a_norm", {kv}, d.index);
      l.Bind(m, d.tensors, "kv_b",
             {kv, Product(d.kv_heads, m.key_head_width - m.rope.width +
                                          m.value_head_width)},
             d.index);
      l.Bind(m, d.tensors, "attention_output",
             {Product(d.query_heads, m.value_head_width), m.embedding_width},
             d.index);
      l.Bind(m, d.tensors, layout.norm.post_role, {m.embedding_width}, d.index);
    } else if (layout.qkv_role) {
      if (spec && spec->routing.expert_groups && q != m.embedding_width)
        l.Fail("grouped fused QKV requires model-width query projection");
      const auto kv2 = Product(2, Product(m.key_head_width, d.kv_heads));
      if (q > uint64_t(INT64_MAX) - kv2)
        l.Fail("fused QKV extent overflow");
      l.Bind(m, d.tensors, layout.qkv_role, {m.embedding_width, q + kv2},
             d.index);
      if (layout.fused_qkv_bias)
        l.Bind(m, d.tensors, "fused_qkv_bias", {q + kv2}, d.index);
      l.Bind(m, d.tensors, "attention_output", {q, m.embedding_width}, d.index);
    } else {
      BindAttention(l, m, d,
                    Product(q, spec && spec->mixer.gated_delta ? 2 : 1),
                    attention.geometry == AttentionGeometry::kMixedWidth &&
                        !d.attention_window && !m.layer_input_width);
    }
    if (layout.gate != AttentionGate::kNone)
      l.Bind(m, d.tensors, "attention_gate",
             {m.embedding_width,
              layout.gate == AttentionGate::kPerHead ? d.query_heads : q},
             d.index);
    if (layout.attention_sink)
      l.Bind(m, d.tensors, "attention_sink", {d.query_heads}, d.index,
             attention.geometry == AttentionGeometry::kAsymmetric);
    if (layout.output_bias)
      l.Bind(m, d.tensors, "attention_output_bias", {m.embedding_width},
             d.index);
    if (attention.head_norm)
      BindHeadNorms(l, m, d);
    if (attention.projection_norm) {
      const auto kv = Product(head, d.kv_heads);
      if (((!spec || spec->rope_schedule.layers != LayerRope::kFixedPartial) &&
           q != m.embedding_width) ||
          (m.family == "olmoe" && kv != m.embedding_width))
        l.Fail("unsupported projected query/key norm geometry");
      l.Bind(m, d.tensors, "query_norm", {q}, d.index);
      l.Bind(m, d.tensors, "key_norm", {kv}, d.index);
    }
    if (attention.qkv_bias) {
      const auto kv = Product(m.key_head_width, d.kv_heads);
      l.Bind(m, d.tensors, "query_bias", {q}, d.index);
      l.Bind(m, d.tensors, "key_bias", {kv}, d.index);
      l.Bind(m, d.tensors, "value_bias", {kv}, d.index);
    }
  }
  if (taps && (!attention_count || !convolution_count))
    l.Fail("hybrid decoder requires attention and short-convolution layers");
}
namespace {
// These policies describe actual routing math. Common metadata checks, tensor
// rank/extent binding and shared-width ownership do not belong to each family.
void ReadDecoderExperts(const Loader &l, ModelDescriptor &m,
                        const ArchitectureSpec &spec) {
  const bool gated = spec.routing.dispatch == RoutingDispatch::kGatedShared;
  RoutedExpertsDescriptor e;
  e.expert_count = l.Int("expert_count");
  e.experts_per_token = l.Int("expert_used_count");
  const bool implied_widths = gated && !spec.mixer.gated_delta;
  std::optional<uint64_t> implied_expert_width;
  if (implied_widths) {
    const auto total = l.Int("feed_forward_length");
    if (!e.experts_per_token)
      l.Fail("missing shared expert fanout");
    if (total % e.experts_per_token && !l.Field("expert_feed_forward_length"))
      l.Fail("invalid implied routed feed-forward width");
    implied_expert_width = total / e.experts_per_token;
  }
  e.feed_forward_width =
      l.Int(spec.routing.width_from_feed_forward ? "feed_forward_length"
                                                 : "expert_feed_forward_length",
            implied_expert_width);
  if (spec.routing.width_from_feed_forward &&
      l.Int("expert_feed_forward_length", e.feed_forward_width, false) !=
          e.feed_forward_width)
    l.Fail("conflicting routed feed-forward widths");
  e.shared_feed_forward_width =
      l.Int("expert_shared_feed_forward_length",
            implied_widths ? l.Int("feed_forward_length") : 0, false);
  const bool corrected =
      spec.routing.dispatch == RoutingDispatch::kCorrectedTop8;
  const bool corrected4 =
      spec.routing.dispatch == RoutingDispatch::kCorrectedTop4;
  const bool preweighted =
      spec.routing.dispatch == RoutingDispatch::kPreweightedTop1;
  e.shared_expert_count =
      l.Int("expert_shared_count",
            (corrected && spec.shared_experts) || preweighted ? 1 : 0, false);
  if (spec.routing.shared_width_from_count) {
    const auto shared_width =
        Product(e.feed_forward_width, e.shared_expert_count);
    if (e.shared_feed_forward_width &&
        e.shared_feed_forward_width != shared_width)
      l.Fail("shared expert width does not match the source expert count");
    e.shared_feed_forward_width = shared_width;
  }
  e.leading_dense_layers =
      l.Int("leading_dense_block_count",
            ((corrected && spec.shared_experts) || corrected4)
                ? std::nullopt
                : std::optional<uint64_t>(spec.routing.default_dense_layers),
            false);
  if (corrected && spec.shared_experts && !spec.routing.shared_decoder &&
      e.shared_expert_count != 1)
    l.Fail("unsupported corrected sigmoid shared/dense structure");
  if (e.experts_per_token > e.expert_count ||
      e.leading_dense_layers >= m.layers.size() ||
      (spec.shared_experts
           ? ((!gated && !e.shared_expert_count) ||
              !e.shared_feed_forward_width ||
              (gated ? (e.shared_expert_count || e.leading_dense_layers)
                     : e.shared_feed_forward_width % e.shared_expert_count))
           : (e.shared_expert_count || e.shared_feed_forward_width ||
              (!corrected4 && !spec.routing.default_dense_layers &&
               e.leading_dense_layers))))
    l.Fail("unsupported decoder shared/dense expert structure");
  const bool sigmoid = spec.routing.score == RoutingScore::kSigmoid;
  const bool selected = spec.routing.score == RoutingScore::kSelectedLogits;
  const uint64_t function = sigmoid ? 2 : selected ? 3 : 1;
  if (l.Int("expert_gating_func", (spec.required_routing_metadata || corrected4)
                                      ? std::nullopt
                                      : std::optional<uint64_t>(function)) !=
          function ||
      l.Real("expert_weights_scale", spec.required_routing_metadata
                                         ? std::nullopt
                                         : std::optional<double>(1)) !=
          (corrected ? spec.routing.corrected_scale : 1))
    l.Fail("unsupported decoder routing policy");
  const auto *field = l.Field("expert_weights_norm");
  const auto *normalized = field ? std::get_if<bool>(&field->scalar) : nullptr;
  const bool explicit_normalization =
      (sigmoid && !corrected4 && !preweighted && spec.shared_experts) ||
      (spec.routing.shared_decoder && !gated && !corrected &&
       !spec.routing.use_full_softmax_probabilities);
  if ((explicit_normalization &&
       !spec.routing.implicit_selected_normalization && !field) ||
      (field && (field->source_type != 7 || !normalized ||
                 *normalized == (selected || preweighted ||
                                 spec.routing.use_full_softmax_probabilities))))
    l.Fail("unsupported selected expert normalization policy");
  if (spec.routing.shared_decoder && corrected && !sigmoid &&
      l.Int("interleave_moe_layer_step", 1, false) != 1)
    l.Fail("unsupported interleaved dense and routed expert schedule");
  if (preweighted && (e.expert_count != 16 || e.experts_per_token != 1 ||
                      e.shared_expert_count != 1 || e.leading_dense_layers ||
                      l.Int("interleave_moe_layer_step", 1, false) != 1))
    l.Fail("unsupported Llama 4 Scout expert schedule");
  if (spec.routing.expert_groups) {
    const auto groups = l.Int("expert_group_count");
    const auto selected_groups = l.Int("expert_group_used_count");
    if (groups != spec.routing.expert_groups ||
        selected_groups != spec.routing.selected_groups ||
        e.expert_count % groups || e.expert_count / groups < 2 ||
        selected_groups * (e.expert_count / groups) < e.experts_per_token)
      l.Fail("unsupported grouped expert selection geometry");
  } else {
    for (const char *key : {"expert_group_count", "expert_group_used_count"})
      if (l.Int(key, 0, false) > (spec.routing.allow_trivial_groups ? 1 : 0))
        l.Fail(std::string("unsupported expert grouping: ") + key);
  }
  if (!gated && !spec.expert_bias && !spec.expert_correction_role)
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("exp_probs_b") != std::string::npos)
        l.Fail("unsupported expert correction tensor: " + t.name);
  if (!spec.shared_experts)
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("_shexp") != std::string::npos)
        l.Fail("unsupported shared expert tensor: " + t.name);
  m.routed_experts = e;
}
std::vector<float> SwiGluLimits(const Loader &l, const char *key,
                                size_t layers) {
  const auto *field = l.Field(key);
  if (!field)
    return std::vector<float>(layers, 0);
  const auto limit = [&](const MetadataScalar &value) {
    const auto *number = std::get_if<double>(&value);
    if (!number || !std::isfinite(*number) || *number < 0 ||
        *number > std::numeric_limits<float>::max())
      l.Fail(std::string("invalid SwiGLU clamp: ") + key);
    return float(*number == 0 ? 0 : *number);
  };
  if (field->source_type != 9)
    return std::vector<float>(layers, limit(field->scalar));
  if (field->elements_omitted || field->element_count != layers ||
      field->elements.size() != layers)
    l.Fail(std::string("invalid SwiGLU clamp schedule: ") + key);
  std::vector<float> limits;
  limits.reserve(layers);
  for (const auto &value : field->elements)
    limits.push_back(limit(value));
  return limits;
}
void BindDecoderExperts(const Loader &l, const ModelDescriptor &m,
                        const ArchitectureSpec &spec, LayerDescriptor &d) {
  const auto &e = *m.routed_experts;
  if (d.index < e.leading_dense_layers) {
    BindFeedForward(l, m, d);
    return;
  }
  if (spec.shared_experts && !spec.expert_correction_role)
    d.feed_forward_width = e.feed_forward_width;
  BindRoutedExpertWeights(l, m, e, d);
  if (spec.expert_correction_role)
    l.Bind(m, d.tensors, spec.expert_correction_role, {e.expert_count},
           d.index);
  const auto E = m.embedding_width, F = e.feed_forward_width,
             X = e.expert_count;
  if (spec.shared_experts) {
    const auto S = e.shared_feed_forward_width;
    l.Bind(m, d.tensors, "shared_gate", {E, S}, d.index);
    l.Bind(m, d.tensors, "shared_up", {E, S}, d.index);
    l.Bind(m, d.tensors, "shared_down", {S, E}, d.index);
    if (spec.routing.dispatch == RoutingDispatch::kGatedShared)
      l.Bind(m, d.tensors, "shared_router", {E}, d.index);
  }
  if (spec.expert_bias) {
    l.Bind(m, d.tensors, "expert_router_bias", {X}, d.index);
    l.Bind(m, d.tensors, "expert_gate_bias", {F, X}, d.index);
    l.Bind(m, d.tensors, "expert_up_bias", {F, X}, d.index);
    l.Bind(m, d.tensors, "expert_down_bias", {E, X}, d.index);
  }
}
} // namespace
void ReadArchitecture(const Loader &l, ModelDescriptor &m,
                      const ArchitectureSpec &architecture,
                      DecoderCausality causality) {
  if (architecture.mixer.repeated_loop) {
    ReadDecoderShape(l, m);
    ReadLoopFacts(l, m);
    return;
  }
  if (architecture.mixer.decision_policy &&
      causality == DecoderCausality::kCausal &&
      (architecture.publication == SourcePublication::kHostManaged ||
       l.Field("decision.type"))) {
    ReadDecisionFacts(l, m);
    ReadArchitecture(l, m, *FindArchitectureSpec("lfm3-d1"),
                     DecoderCausality::kNoncausal);
    return;
  }
  const auto taps = architecture.mixer.shortconv_taps;
  const bool gated = architecture.mixer.gated_delta;
  const bool asymmetric =
      architecture.attention.geometry == AttentionGeometry::kAsymmetric;
  if (architecture.ffn == FeedForward::kRouted ||
      architecture.checkpoint_scales)
    ReadDecoderGeometry(l, m, taps != 0, gated || architecture.auxiliary_tail,
                        architecture.feed_forward_key, asymmetric, causality,
                        architecture.checkpoint_scales);
  else
    ReadDecoderDimensions(
        l, m, taps != 0, gated || architecture.auxiliary_tail, causality,
        architecture.attention.geometry == AttentionGeometry::kLowRank);
  const auto spec = DecoderSpecForLayers(architecture, m.layers.size());
  const bool factored_partial =
      spec.rope_schedule.layers == LayerRope::kFactoredPartial;
  const bool mixed = spec.attention.geometry == AttentionGeometry::kMixedWidth;
  if (spec.window.pattern == WindowPattern::kNone && !mixed)
    l.Unsupported("attention.sliding_window");
  if (spec.rope_schedule.layers == LayerRope::kFixedPartial ||
      spec.mixer.layer_adjacent_rope)
    l.Unsupported("rope.dimension_sections");
  const bool low_rank = spec.attention.geometry == AttentionGeometry::kLowRank;
  if (low_rank)
    m.low_rank_attention = LowRankAttentionDescriptor{
        l.Int("attention.q_lora_rank"), l.Int("attention.kv_lora_rank")};
  if (taps && spec.window.pattern == WindowPattern::kNone)
    l.Unsupported("attention.sliding_window_pattern");
  if (spec.ffn == FeedForward::kRouted && !mixed)
    ReadDecoderExperts(l, m, spec);
  if ((spec.window.pattern == WindowPattern::kPeriodic &&
       spec.rope_schedule.layers == LayerRope::kLocalBase) &&
      l.Real("final_logit_softcapping", 0, false) != 0)
    l.Fail("unsupported decoder final logit softcap");
  if (asymmetric) {
    const double scale = l.Real("attention.value_scale", 1, false);
    if (!std::isfinite(scale))
      l.Fail("invalid attention output scale");
    m.attention_output_scale = scale == 0 ? 1 : scale;
  }
  const auto stored_rotary_width = m.rope.width;
  if (factored_partial) {
    if (m.key_head_width != 128 || stored_rotary_width != 128 ||
        l.Int("moe_every_n_layers", 1, false) != 1)
      l.Fail("unsupported factored partial rotary or MoE schedule");
    m.rope.width = stored_rotary_width / 2;
  }
  if (spec.rotary == DecoderRotary::kLongRope) {
    m.rope.base = l.Real("rope.freq_base");
    m.rope.original_context = l.Int("rope.scaling.original_context_length");
    m.rope.longrope_amplitude = float(l.Real("rope.scaling.attn_factor"));
    m.rope.scaling_kind = "longrope";
    if (l.String("rope.scaling.type", "longrope") != "longrope" ||
        m.key_head_width != 128 || m.rope.width != 96 ||
        !m.rope.original_context)
      l.Fail("unsupported LongRoPE factor geometry");
  } else {
    if (m.rope.width != m.key_head_width &&
        spec.rope_schedule.layers != LayerRope::kLocalWidth &&
        spec.rope_schedule.layers != LayerRope::kFixedPartial &&
        !spec.rope_schedule.VariableQueryHeads() && !low_rank && !gated)
      l.Fail("invalid RoPE width");
    ReadRope(l, m, l.Real("rope.freq_base", spec.default_rope_base));
    if (spec.rotary == DecoderRotary::kPlain && m.rope.scaling_kind == "yarn")
      l.Fail("unsupported plain decoder RoPE scaling");
  }
  if (mixed)
    ReadPaddedDecoderFacts(l, m);
  if (gated)
    ReadGatedDeltaFacts(l, m, spec.rotary != DecoderRotary::kPlain);
  if (low_rank) {
    m.rope.longrope_amplitude = float(l.Real("rope.scaling.attn_factor", 1));
    const auto &ranks = *m.low_rank_attention;
    if (m.key_head_width > 128 || !m.value_head_width ||
        m.value_head_width > 128 || !m.rope.width ||
        m.rope.width >= m.key_head_width || m.rope.width % 2 ||
        !ranks.query_rank || ranks.query_rank > 32768 ||
        ranks.query_rank % 32 || !ranks.kv_rank || ranks.kv_rank > 32768 ||
        ranks.kv_rank % 32)
      l.Fail("unsupported low-rank positional/nonpositional head geometry");
  }
  if (spec.vision != TextVision::kNone)
    ReadVisionLanguageTextFacts(
        l, m, spec.vision == TextVision::kInterleavedSections);
  if (!spec.attention.head_norm && !spec.attention.projection_norm && !mixed)
    RejectHeadNorms(l, spec.family);
  if (spec.mixer.layer_adjacent_rope &&
      FindTensor(l.catalog, "rope_freqs.weight"))
    l.Fail("layer rotary decoder requires implicit frequencies");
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
  if (spec.layout.norm.centered_shared_input) {
    const auto logit_multiplier = l.Real(
        "logit_scale",
        m.family == "cohere2" ? std::nullopt : std::optional<double>(0), false);
    if (logit_multiplier < 0 ||
        (m.family == "command-r" && m.layers.size() >= 64) ||
        l.Real("rope.freq_base_swa", m.rope.base, false) != m.rope.base ||
        FindTensor(l.catalog, "rope_freqs.weight"))
      l.Fail("unsupported centered parallel decoder profile");
  }
  if (spec.checkpoint_scales) {
    if (l.Int("expert_count", 0, false) || l.Int("expert_used_count", 0, false))
      l.Fail("unsupported expert metadata in dense Granite");
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("rope_freqs.weight") != std::string::npos ||
          t.name.find("rope_factors") != std::string::npos)
        l.Fail("unsupported Granite rotary factors: " + t.name);
    const auto nonzero_scale = [&](const char *key) {
      const auto scale = l.Real(key, 0, false);
      return scale == 0 ? 1.0 : scale;
    };
    m.decoder_scales = ModelDescriptor::DecoderScales{
        nonzero_scale("embedding_scale"), nonzero_scale("residual_scale"),
        nonzero_scale("attention.scale"), l.Real("logit_scale")};
    if (!l.Field("attention.scale") || l.Real("attention.scale", 0, false) == 0)
      m.decoder_scales->attention = 1 / std::sqrt(double(m.key_head_width));
    if (const auto *f = l.Field("rope.scaling.finetuned");
        f && std::get_if<bool>(&f->scalar) && !std::get<bool>(f->scalar))
      l.Fail("disabled Granite rotary schedule is unsupported");
    if (l.Field("deepstack_mapping"))
      l.Unsupported("deepstack_mapping");
  }
  if (spec.output.cap &&
      (l.Real("logit_scale") != spec.output.scale ||
       l.Real("final_logit_softcapping") != spec.output.cap ||
       m.rope.scaling_factor != 1))
    l.Fail("unsupported decoder output scalar policy");
  const bool gemma2 = std::string_view(spec.family) == "gemma2";
  if (gemma2) {
    m.attention_logit_softcap = l.Real("attn_logit_softcapping", 50, false);
    m.final_logit_softcap = l.Real("final_logit_softcapping", 30, false);
    if (!std::isfinite(m.attention_logit_softcap) ||
        m.attention_logit_softcap < 0 ||
        !std::isfinite(m.final_logit_softcap) || m.final_logit_softcap < 0)
      l.Fail("invalid Gemma2 logit softcap");
  }
  const bool scout = spec.routing.dispatch == RoutingDispatch::kPreweightedTop1;
  const auto window =
      spec.window.pattern == WindowPattern::kNone
          ? 0
          : l.Int("attention.sliding_window",
                  spec.required_window
                      ? std::nullopt
                      : std::optional<uint64_t>(
                            scout    ? 8192
                            : gemma2 ? 4096
                                     : spec.window.default_width),
                  spec.required_window);
  if (scout && window != 8192)
    l.Fail("unsupported Llama 4 Scout chunk width");
  if (scout && l.Real("rope.freq_base_swa", m.rope.base, false) != m.rope.base)
    l.Fail("unsupported Llama 4 Scout local frequency base");
  const auto *integer_map =
      spec.window.pattern == WindowPattern::kIntegerLayerMap
          ? l.Field("attention.sliding_window_pattern")
          : nullptr;
  if (spec.window.pattern == WindowPattern::kIntegerLayerMap &&
      (!integer_map || integer_map->source_type != 9 ||
       (integer_map->element_type != 4 && integer_map->element_type != 5) ||
       integer_map->elements_omitted ||
       (integer_map->element_count != m.layers.size() &&
        integer_map->element_count != m.stored_layer_count) ||
       integer_map->elements.size() != integer_map->element_count))
    l.Fail("invalid integer attention window schedule");
  const bool boolean_map = spec.rope_schedule.layers == LayerRope::kLocalWidth;
  const bool boolean_window =
      (spec.window.pattern == WindowPattern::kLayerMap &&
       spec.rope_schedule.layers == LayerRope::kLocalBase);
  const bool window_map = boolean_map || boolean_window || factored_partial;
  const bool periodic = spec.window.pattern == WindowPattern::kRopeEnabled;
  const bool coupled = spec.window.pattern == WindowPattern::kRopeMap;
  const bool independent = spec.rope_schedule.layers == LayerRope::kIndependent;
  const bool periodic_rope =
      (spec.window.pattern == WindowPattern::kPeriodic &&
       spec.rope_schedule.layers == LayerRope::kLocalBase);
  const bool partial = spec.rope_schedule.layers == LayerRope::kPartial;
  const bool alternating = spec.window.pattern == WindowPattern::kAlternating;
  const auto *gemma_pattern =
      gemma2 ? l.Field("attention.sliding_window_pattern") : nullptr;
  const bool gemma_array = gemma_pattern && gemma_pattern->source_type == 9;
  const auto period =
      gemma2 && !gemma_array
          ? l.Int("attention.sliding_window_pattern", spec.window.period, false)
      : (periodic_rope || partial)
          ? l.Int("attention.sliding_window_pattern", spec.window.period, false)
      : alternating
          ? l.Int("attention.sliding_window_pattern", spec.window.period)
          : 0;
  if ((alternating || partial) && period != spec.window.period)
    l.Fail("unsupported decoder alternating attention pattern");
  const auto *pattern = (window_map || periodic || independent || coupled)
                            ? l.Field("attention.sliding_window_pattern")
                            : nullptr;
  const bool array = pattern && pattern->source_type == 9;
  const auto coupled_period =
      coupled && !array
          ? l.Int("attention.sliding_window_pattern", spec.window.period, false)
          : 0;
  if ((window_map || periodic || independent || coupled) &&
      ((!pattern && !scout && !spec.window.use_default) ||
       ((window_map || independent) && !array && !gemma2) ||
       (array &&
        (pattern->element_type != 7 || pattern->elements_omitted ||
         (pattern->element_count !=
              (factored_partial ? m.stored_layer_count : m.layers.size()) &&
          (!coupled || pattern->element_count != m.stored_layer_count)) ||
         pattern->elements.size() != pattern->element_count)) ||
       (pattern && !array && !gemma2 && !coupled &&
        l.Int("attention.sliding_window_pattern") !=
            spec.rope_schedule.disabled_every)))
    l.Fail("invalid decoder per-layer window schedule");
  const auto *rope_pattern =
      independent ? l.Field("attention.rope_pattern") : nullptr;
  if (independent &&
      (!rope_pattern || rope_pattern->source_type != 9 ||
       rope_pattern->element_type != 7 || rope_pattern->elements_omitted ||
       rope_pattern->element_count != m.layers.size() ||
       rope_pattern->elements.size() != m.layers.size()))
    l.Fail("invalid decoder independent rotary schedule");
  const auto localbase =
      gemma2 || integer_map ? l.Real("rope.freq_base_swa", m.rope.base, false)
      : (periodic_rope || factored_partial)
          ? l.Real("rope.freq_base_swa", 10000)
      : (window_map || partial) ? l.Real("rope.freq_base_swa")
                                : m.rope.base;
  const auto localwidth =
      factored_partial ? l.Int("rope.dimension_count_swa", stored_rotary_width)
      : (boolean_map || partial) ? l.Int("rope.dimension_count_swa")
                                 : m.rope.width;
  if (localwidth > m.key_head_width || localwidth % 2)
    l.Fail("invalid local RoPE width");
  BindGlobals(l, m);
  if (spec.layout.vocabulary_bias)
    l.Bind(m, m.globals, "vocabulary_bias", {m.vocabulary_size});
  if (spec.layout.norm.affine_layer_norm)
    l.Bind(m, m.globals, "output_norm_bias", {m.embedding_width});
  if (mixed)
    BindPaddedDecoderGlobals(l, m);
  if (taps) {
    ShortConvolutionDescriptor conv;
    conv.width = m.embedding_width;
    conv.kernel = l.Int("shortconv.l_cache");
    if (conv.kernel < 2)
      l.Fail("short convolution requires at least two taps");
    conv.history_rows = conv.kernel - 1;
    m.short_convolution = conv;
  }
  if (spec.mixer.required_frequencies)
    l.Bind(m, m.globals, "rope_frequencies", {m.key_head_width / 2});
  if (spec.rotary == DecoderRotary::kLongRope || low_rank)
    for (const char *role : {"rope_factors_short", "rope_factors_long"})
      l.Bind(m, m.globals, role, {m.rope.width / 2});
  if ((spec.rotary == DecoderRotary::kAdjacent ||
       spec.mixer.optional_neox_frequencies) &&
      !spec.mixer.required_frequencies)
    l.Bind(m, m.globals, "rope_frequencies", {m.rope.width / 2}, std::nullopt,
           true);
  if (asymmetric)
    for (auto &layer : m.layers) {
      layer.key_head_width = m.key_head_width;
      layer.value_head_width = m.value_head_width;
    }
  BindDecoderAttentionLayers(l, m, spec.attention, &spec);
  std::vector<float> routed_limits, shared_limits;
  if (spec.routing.swiglu_limits) {
    routed_limits = SwiGluLimits(l, "swiglu_clamp_exp", m.stored_layer_count);
    shared_limits = SwiGluLimits(l, "swiglu_clamp_shexp", m.stored_layer_count);
  }
  for (auto &d : m.layers) {
    if (mixed) {
      BindFeedForward(l, m, d);
      BindPaddedDecoderLayer(l, m, d);
      continue;
    }
    bool scheduled = spec.rope_schedule.Enabled(d.index);
    if (independent) {
      const auto *flag = std::get_if<bool>(&rope_pattern->elements[d.index]);
      if (!flag)
        l.Fail("nonboolean decoder rotary flag");
      scheduled = *flag;
    }
    bool local = gemma2 ? (!period || d.index % period < period - 1)
                        : periodic && scheduled;
    if (partial)
      local = d.index % period != 0;
    if (periodic_rope)
      local = window && (!period || d.index % period < period - 1);
    if (coupled)
      local = !coupled_period || d.index % coupled_period < coupled_period - 1;
    if (alternating)
      local = d.index % period == 0;
    if (integer_map) {
      const auto &item = integer_map->elements[d.index];
      const auto *unsigned_flag = std::get_if<uint64_t>(&item);
      const auto *signed_flag = std::get_if<int64_t>(&item);
      if ((!unsigned_flag || *unsigned_flag > 1) &&
          (!signed_flag || (*signed_flag != 0 && *signed_flag != 1)))
        l.Fail("invalid integer attention window flag");
      local = unsigned_flag ? *unsigned_flag == 1
                            : signed_flag && *signed_flag == 1;
    }
    if (array) {
      const auto *flag = std::get_if<bool>(&pattern->elements[d.index]);
      if (!flag || (periodic && *flag != scheduled))
        l.Fail("invalid decoder window flag");
      local = *flag;
    }
    if (coupled)
      scheduled = local;
    if (d.kind == LayerKind::kShortConvolution && local)
      l.Fail("short convolution cannot have an attention window");
    if (local && !window)
      l.Fail("local layer requires positive sliding window");
    d.attention_window =
        (local || spec.window.pattern == WindowPattern::kUniform) ? window : 0;
    d.rope_base = local ? localbase : m.rope.base;
    d.rope_enabled = scheduled;
    if (spec.rope_schedule.disabled_every || partial || alternating ||
        boolean_map || factored_partial || independent || coupled || low_rank)
      d.rope_width = scheduled ? (local ? localwidth : m.rope.width) : 0;
    if (asymmetric)
      d.rope_width = m.rope.width;
    if (spec.ffn == FeedForward::kRouted) {
      BindDecoderExperts(l, m, spec, d);
      if (spec.routing.swiglu_limits &&
          d.index >= m.routed_experts->leading_dense_layers) {
        d.routed_swiglu_limit = routed_limits[d.index];
        d.shared_swiglu_limit = shared_limits[d.index];
      }
    } else if (spec.layout.fused_ffn) {
      l.Bind(m, d.tensors, "gate_up",
             {m.embedding_width, Product(2, d.feed_forward_width)}, d.index);
      l.Bind(m, d.tensors, "ffn_down",
             {d.feed_forward_width, m.embedding_width}, d.index);
    } else if (spec.layout.ffn_activation != FfnActivation::kSwiGlu) {
      l.Bind(m, d.tensors, "ffn_up", {m.embedding_width, d.feed_forward_width},
             d.index);
      l.Bind(m, d.tensors, "ffn_down",
             {d.feed_forward_width, m.embedding_width}, d.index);
      if (spec.layout.ffn_bias) {
        l.Bind(m, d.tensors, "ffn_up_bias", {d.feed_forward_width}, d.index);
        l.Bind(m, d.tensors, "ffn_down_bias", {m.embedding_width}, d.index);
      }
    } else {
      BindFeedForward(l, m, d);
    }
  }
  if (gated && spec.ffn == FeedForward::kRouted) {
    std::string error;
    if (!CheckRoutedGdnCapabilities(m, spec.mixer.grouped_gdn_inputs, &error))
      l.Fail(error);
  }
  for (const auto &t : l.catalog.tensors) {
    if (IsAuxiliaryLayerTensor(m, t.name))
      continue;
    if (spec.mixer.require_all_tensors) {
      bool bound = false;
      for (const auto &b : m.globals)
        bound |= b.tensor.name == t.name;
      for (const auto &layer : m.layers)
        for (const auto &b : layer.tensors)
          bound |= b.tensor.name == t.name;
      if (!bound)
        l.Fail("unsupported decoder tensor: " + t.name);
    }
    if ((spec.layout.norm.sandwich || spec.attention.projection_norm ||
         (spec.layout.norm.centered_shared_input &&
          !spec.layout.norm.affine_layer_norm)) &&
        !spec.attention.qkv_bias && t.name.find(".bias") != std::string::npos) {
      const bool correction =
          spec.expert_correction_role &&
          std::any_of(m.layers.begin(), m.layers.end(), [&](const auto &layer) {
            return std::any_of(layer.tensors.begin(), layer.tensors.end(),
                               [&](const auto &binding) {
                                 return binding.role ==
                                            spec.expert_correction_role &&
                                        binding.tensor.name == t.name;
                               });
          });
      if (!correction)
        l.Fail("unsupported decoder bias tensor: " + t.name);
    }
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
