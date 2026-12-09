// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/platforms.h"
#include "lib/serving/library_resources.h"
#include <array>
#include <utility>

namespace hrx::loomify_gguf {
namespace {

const std::array<PlatformProfile, 2> &RegisteredPlatforms() {
  static const auto profiles = [] {
    PlatformCapabilities capabilities{
        .attention_narrow = resources::kGfx11AttentionH128Gqa2,
        .attention_wide = resources::kGfx11AttentionH512Schedule,
        .attention_h256_wmma = resources::kGfx11AttentionH256Schedule,
        .attention_paged16 = resources::kGfx11AttentionPaged16,
        .inkling2 = resources::kGfx11Inkling2,
        .indexed_experts_r8 = resources::kGfx11IndexedExpertsR8,
        .attention_h256_flash2 = resources::kGfx11AttentionH256Flash2,
        .chunked_gdn = resources::kGfx11ChunkedGdn,
        .early_bindings = {{"llm.platform.attention.wide_split_rows"}},
    };
    PlatformProfile generic{
        "amdgpu:gfx11-generic",
        "amdgpu",
        resources::kGfx11Targets,
        {resources::kGfx11AttentionDecode, resources::kGfx11ScaledF16Projection,
         capabilities.attention_h256_wmma, capabilities.attention_wide,
         capabilities.attention_narrow, capabilities.attention_paged16,
         capabilities.inkling2},
        std::move(capabilities),
    };
    auto tuned = generic;
    tuned.selector = "amdgpu:gfx1151";
    tuned.products.push_back(resources::kGfx11DirectF32Projection);
    tuned.capabilities.early_bindings = {
        {"llm.platform.normalization.flat_scaled_f16_prefill"},
        {"llm.platform.normalization.fused_q8_prefill"},
        {"llm.platform.embedding.rms_q8_prefill"},
        {"llm.platform.routing.parallel_softmax_top8"},
        {"llm.platform.projection.cooperative_raw_singleton"},
        {"llm.platform.projection.decode_rows_enabled"},
        {"llm.platform.projection.checked_gated_prefill", 512},
        {"llm.platform.projection.donor_q4_prefill_shapes", 512},
        {"llm.platform.projection.m256", 512},
        {"llm.platform.attention.paged16.enabled"},
        {"llm.platform.attention.grouped_h128_decode"},
        {"llm.platform.attention.wide_split_rows"},
        {"llm.platform.projection.singleton_qkv"},
        // Gemma4 owns the PLE callers and checks their row, layout and codec
        // policy.
        {"llm.platform.projection.gemma4_singleton_gemv"},
        {"llm.platform.projection.raw_bulk_prefill"},
        // The projection consumers check the operand geometry and execution
        // policy.
        {"llm.platform.projection.split_q8_t4", 4},
        {"llm.platform.projection.split_q8_t8", 8},
        {"llm.platform.projection.q4_0_attention_residual", 128},
        {"llm.platform.attention.direct_flash2", 512},
        // These Llama attention callers check head geometry and cache layout.
        {"llm.platform.attention.llama_short_split"},
        {"llm.platform.attention.llama_direct_value_cache", 512},
        {"llm.platform.attention.llama_fused_rope"},
    };
    return std::array{std::move(generic), std::move(tuned)};
  }();
  return profiles;
}

} // namespace

const PlatformProfile *SelectPlatform(std::string_view selector) {
  for (const auto &profile : RegisteredPlatforms()) {
    if (selector == profile.selector)
      return &profile;
  }
  return nullptr;
}

std::string MaintainedPlatforms() {
  std::string selectors;
  for (const auto &profile : RegisteredPlatforms()) {
    if (!selectors.empty())
      selectors += ", ";
    selectors += profile.selector;
  }
  return selectors;
}

} // namespace hrx::loomify_gguf
