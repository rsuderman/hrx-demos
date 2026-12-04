// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/platforms.h"
#include "lib/serving/library_resources.h"
namespace hrx::loomify_gguf {
const PlatformFiles *SelectPlatform(std::string_view selector) {
  static const PlatformFiles gfx11{"amdgpu:gfx11-generic",
                                   "amdgpu",
                                   resources::kGfx11Targets,
                                   {resources::kGfx11AttentionDecode,
                                    resources::kGfx11ScaledF16Projection,
                                    resources::kGfx11AttentionH256Schedule,
                                    resources::kGfx11AttentionH512Schedule,
                                    resources::kGfx11AttentionH128Gqa2}};
  static const PlatformFiles gfx1151{"amdgpu:gfx1151", gfx11.backend,
                                     gfx11.targets, gfx11.products};
  if (selector == gfx11.selector)
    return &gfx11;
  return selector == gfx1151.selector ? &gfx1151 : nullptr;
}
} // namespace hrx::loomify_gguf
