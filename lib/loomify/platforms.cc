// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/platforms.h"
#include "lib/serving/library_resources.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#ifdef __linux__
#include <unistd.h>
#endif
#include <utility>

namespace hrx::loomify_gguf {
namespace {

const std::array<PlatformProfile, 2> &RegisteredPlatforms() {
  static const auto profiles = [] {
    constexpr PlatformIsa isa{true, true, MmaAbi::kWmmaGfx11, true};
    PlatformCapabilities capabilities{
        .attention_narrow = resources::kGfx11AttentionH128Gqa2,
        .attention_wide = resources::kGfx11AttentionH512Schedule,
        .attention_h256_wmma = resources::kGfx11AttentionH256Schedule,
        .attention_paged16 = resources::kGfx11AttentionPaged16,
        .inkling2 = resources::kGfx11Inkling2,
        .indexed_experts_r8 = resources::kGfx11IndexedExpertsR8,
        .attention_h256_flash2 = resources::kGfx11AttentionH256Flash2,
        .chunked_gdn = resources::kGfx11ChunkedGdn,
        .required_isa = isa,
    };
    PlatformProfile generic{
        "amdgpu:gfx11-generic",
        "amdgpu",
        resources::kGfx11Targets,
        resources::kWmmaGfx11,
        {resources::kGfx11AttentionDecode, resources::kGfx11ScaledF16Projection,
         capabilities.attention_h256_wmma, capabilities.attention_wide,
         capabilities.attention_narrow, capabilities.attention_paged16,
         capabilities.inkling2},
        std::move(capabilities),
        isa,
        {.wide_partition_tokens = 32,
         .wide_split_min_context = 128,
         .integer_m256_min_rows = 256,
         .early_bindings = {{"llm.platform.attention.wide_split_rows"}}},
    };
    auto tuned = generic;
    tuned.selector = "amdgpu:gfx1151";
    tuned.targets = resources::kGfx1151Targets;
    tuned.products.push_back(resources::kGfx11DirectF32Projection);
    tuned.tuning.compute_units = 40;
    tuned.tuning.mall_bytes = 32 * 1024 * 1024;
    tuned.tuning.early_bindings = {
        {"llm.platform.normalization.flat_scaled_f16_prefill"},
        {"llm.platform.normalization.fused_q8_prefill"},
        {"llm.platform.embedding.rms_q8_prefill"},
        {"llm.platform.routing.parallel_softmax_top8"},
        {"llm.platform.experts.bucket_q8_wmma_enabled"},
        {"llm.platform.projection.cooperative_raw_singleton"},
        {"llm.platform.projection.decode_rows_enabled"},
        {"llm.platform.projection.checked_gated_prefill", 512},
        {"llm.platform.projection.donor_q4_prefill_shapes", 512},
        {"llm.platform.projection.m256", 512},
        {"llm.platform.projection.m128_block32_prefill", 512},
        {"llm.platform.normalization.post_add"},
        {"llm.platform.attention.paged16.enabled"},
        {"llm.platform.attention.grouped_h128_decode"},
        {"loomify.attention.grouped_h128_gqa7"},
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

const char *MmaProductFor(MmaAbi abi) {
  switch (abi) {
  case MmaAbi::kWmmaGfx11:
    return resources::kWmmaGfx11;
  case MmaAbi::kNone:
  case MmaAbi::kWmmaGfx12:
  case MmaAbi::kMfmaGfx942:
  case MmaAbi::kMfmaGfx950:
    return nullptr;
  }
  return nullptr;
}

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

PlatformResolution ResolvePlatform(std::string_view requested,
                                   const std::vector<uint32_t> &live_targets) {
  if (requested != "auto") {
    if (const auto *profile = SelectPlatform(requested))
      return {profile, {}};
    return {nullptr, "unsupported platform '" + std::string(requested) +
                         "'; maintained platforms: " + MaintainedPlatforms()};
  }
  if (live_targets.empty())
    return {
        &RegisteredPlatforms().front(),
        "no accessible AMD GPU detected; using the offline gfx11-generic recipe"};
  const auto target = live_targets.front();
  if (std::any_of(live_targets.begin(), live_targets.end(),
                  [target](uint32_t other) { return target != other; }))
    return {
        nullptr,
        "different live AMD GPU targets detected; select --platform explicitly"};
  const auto *profile = target == 110501       ? &RegisteredPlatforms().back()
                        : target / 10000 == 11 ? &RegisteredPlatforms().front()
                                               : nullptr;
  if (!profile)
    return {nullptr, "no maintained recipe for live AMD GPU target " +
                         std::to_string(target) +
                         "; select --platform for offline export"};
  return {profile, "detected AMD GPU target " + std::to_string(target) +
                       "; using " + profile->selector};
}

PlatformResolution DetectPlatform(std::string_view requested) {
  if (requested != "auto")
    return ResolvePlatform(requested, {});
#ifdef __linux__
  // KFD sysfs has no process-local ordinals. A runtime visibility filter must
  // be resolved by the caller rather than guessed from physical node order.
  for (const char *visibility :
       {"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL", "HSA_OVERRIDE_GFX_VERSION"})
    if (std::getenv(visibility))
      return {nullptr, std::string(visibility) +
                           " is set; select --platform explicitly"};
  std::vector<uint32_t> targets;
  if (access("/dev/kfd", R_OK | W_OK) == 0) {
    std::error_code error;
    namespace fs = std::filesystem;
    fs::directory_iterator nodes("/sys/class/kfd/kfd/topology/nodes", error);
    for (; !error && nodes != fs::directory_iterator();
         nodes.increment(error)) {
      std::ifstream properties(nodes->path() / "properties");
      std::string key;
      uint32_t target = 0;
      uint32_t render_minor = 0;
      uint32_t value;
      while (properties >> key >> value) {
        if (key == "gfx_target_version")
          target = value;
        if (key == "drm_render_minor")
          render_minor = value;
      }
      const auto render_node =
          "/dev/dri/renderD" + std::to_string(render_minor);
      if (target && render_minor &&
          access(render_node.c_str(), R_OK | W_OK) == 0)
        targets.push_back(target);
    }
    if (error && error != std::errc::no_such_file_or_directory)
      return {
          nullptr,
          "cannot enumerate AMD GPU topology; select --platform explicitly"};
  }
  return ResolvePlatform(requested, targets);
#else
  return ResolvePlatform(requested, {});
#endif
}

} // namespace hrx::loomify_gguf
