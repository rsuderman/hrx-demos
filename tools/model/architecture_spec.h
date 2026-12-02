// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#define HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#include <string_view>
#include <cstdint>
namespace hrx::model {
enum class DecoderAttention { kPlain, kBiased, kHeadNorm, kLowRank };
enum class DecoderRotary { kPlain, kYarn, kTemperature, kLongRope };
enum class DecoderWindow { kNone, kUniform, kBooleanMap, kPeriodicNoRope };
enum class AttentionGate { kNone, kPerHead, kPerChannel };
struct DecoderLayout {
  const char *qkv_role = nullptr;
  bool fused_ffn = false;
  AttentionGate gate = AttentionGate::kNone;
  bool sandwich_norm = false;
  bool canonical_qkv = false;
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
  uint32_t no_rope_interval = 0;
  bool tied_output_required = false;
  DecoderLayout layout;
  DecoderWindow window = DecoderWindow::kNone;
  uint32_t head_width = 128;
  DecoderOutput output;
};
const ArchitectureSpec *FindArchitectureSpec(std::string_view family);
} // namespace hrx::model
#endif
