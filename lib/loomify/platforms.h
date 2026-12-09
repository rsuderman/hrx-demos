// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_PLATFORMS_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_PLATFORMS_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::loomify_gguf {

struct EarlyScheduleBinding {
  const char *key;
  // Zero enables the binding for every prefill capacity.
  uint64_t capacity = 0;
};

struct PlatformCapabilities {
  // Optional stock products with geometry or model-family constraints.
  const char *attention_narrow = nullptr;
  const char *attention_wide = nullptr;
  const char *attention_h256_wmma = nullptr;
  const char *attention_paged16 = nullptr;
  const char *inkling2 = nullptr;

  // Optional products added only when the workload qualifies.
  const char *indexed_experts_r8 = nullptr;
  const char *attention_h256_flash2 = nullptr;
  const char *chunked_gdn = nullptr;
  std::vector<EarlyScheduleBinding> early_bindings;
};

// A maintained generation recipe, not a physical device or a numerical policy.
struct PlatformProfile {
  const char *selector;
  const char *backend;
  const char *targets;
  std::vector<const char *> products;
  PlatformCapabilities capabilities;
};

const PlatformProfile *SelectPlatform(std::string_view selector);
std::string MaintainedPlatforms();

} // namespace hrx::loomify_gguf
#endif
