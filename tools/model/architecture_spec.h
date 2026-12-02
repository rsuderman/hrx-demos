// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#define HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#include <string_view>
#include <optional>
#include <cstdint>
namespace hrx::model {
enum class DecoderAttention {
  kPlain,
  kBiased,
  kHeadNorm,
  kLowRank,
  kMixedWidth
};
enum class DecoderRotary { kPlain, kYarn, kTemperature, kLongRope, kAdjacent };
enum class DecoderWindow {
  kNone,
  kUniform,
  kBooleanMap,
  kBooleanWindow,
  kPeriodicNoRope,
  kPeriodicRope,
  kPeriodicPartial,
  kIndependentMap,
  kAlternating
};
enum class AttentionGate { kNone, kPerHead, kPerChannel };
struct DecoderLayout {
  const char *qkv_role = nullptr;
  bool fused_ffn = false;
  AttentionGate gate = AttentionGate::kNone;
  bool sandwich_norm = false;
  bool canonical_qkv = false;
  const char *post_norm_suffix = "ffn_norm.weight";
  bool attention_sink = false, output_bias = false;
  const char *post_norm_role = "post_norm";
  const char *output_norm_suffix = nullptr;
};
enum class ArithmeticMode {
  kCompatibleQ8,
  kCanonicalQ8,
  kScaledF16,
  kOriginalF32
};
struct DecoderOutput {
  double post_epsilon = 0, scale = 1, cap = 0;
  ArithmeticMode arithmetic = ArithmeticMode::kCompatibleQ8;
};
enum class FeedForward { kDense, kRouted };
enum class DecoderRouting {
  kNone,
  kNormalizedSoftmax,
  kDirectNormalizedSoftmax,
  kNormalizedSigmoid,
  kSelectedLogits,
  kCorrectedSigmoidTop8,
  kCorrectedSigmoidTop4,
  kGatedSharedSoftmax
};

enum class SourcePublication {
  kEos,
  kTextAndTurn,
  kThreeStops,
  kEosAndTurn,
  kHostManaged
};
struct DecoderGeometry {
  uint32_t hidden_min = 128, hidden_multiple = 32;
  uint32_t head_width = 128, alternate_head_width = 0;
  uint32_t vocabulary_limit = 262208;
  uint32_t query_heads_limit = 128;
  uint32_t hidden_max = 32768;
};
struct DecoderMixer {
  uint32_t shortconv_taps = 0;
  bool required_frequencies = false;
  bool require_all_tensors = false;
  bool decision_policy = false;
  bool gated_delta = false;
  bool repeated_loop = false;
};
enum class TextVision { kNone, kSections, kInterleavedSections };
// Semantic differences of the ordinary causal RMS/SwiGLU sequence. Product
// membership and platform implementation remain outside the logical model.
struct ArchitectureSpec {
  const char *family;
  const char *backbone;
  DecoderAttention attention;
  DecoderRotary rotary;
  TextVision vision;
  std::optional<double> default_rope_base;
  SourcePublication publication = SourcePublication::kTextAndTurn;
  uint64_t context_limit = 262144;
  FeedForward ffn = FeedForward::kDense;
  uint32_t no_rope_interval = 0;
  bool tied_output_required = false;
  DecoderLayout layout;
  DecoderWindow window = DecoderWindow::kNone;
  DecoderGeometry geometry;
  DecoderOutput output;
  DecoderRouting routing = DecoderRouting::kNone;
  bool shared_experts = false;
  bool expert_bias = false;
  bool sqrt_embedding = false;
  bool required_routing_metadata = false, required_window = false;
  bool untied_output_required = false;
  const char *expert_correction_role = nullptr;
  DecoderMixer mixer;
  const char *feed_forward_key = "feed_forward_length";
  bool raw_publication = false;
  // Absent uses source metadata; present is the authored numerical policy.
  std::optional<double> normalization_epsilon;
};
const ArchitectureSpec *FindArchitectureSpec(std::string_view family);
} // namespace hrx::model
#endif
