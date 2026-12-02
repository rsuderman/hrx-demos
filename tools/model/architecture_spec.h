// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#define HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#include <string_view>
#include <cstdint>
namespace hrx::model {
enum class DecoderAttention { kPlain, kBiased, kHeadNorm, kLowRank };
enum class DecoderRotary { kPlain, kYarn, kTemperature };
enum class FeedForward { kDense, kRouted };
enum class ArithmeticMode {
  kCompatibleQ8,
  kCanonicalQ8,
  kScaledF16,
  kOriginalF32
};
enum class SourcePublication { kEos, kTextAndTurn };
enum class TextVision { kNone, kSections, kInterleavedSections };
// Semantic differences of the ordinary causal RMS/SwiGLU sequence. Product
// membership and platform implementation remain outside the logical model.
struct ArchitectureSpec {
  const char *family;
  const char *backbone;
  DecoderAttention attention;
  DecoderRotary rotary;
  TextVision vision;
  double default_rope_base;
  SourcePublication publication = SourcePublication::kTextAndTurn;
  uint64_t context_limit = 262144;
  FeedForward ffn = FeedForward::kDense;
  bool declarative = true;
};
const ArchitectureSpec *FindArchitectureSpec(std::string_view family);
} // namespace hrx::model
#endif
