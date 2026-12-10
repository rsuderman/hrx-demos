// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PUBLICATION_FIXTURE_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PUBLICATION_FIXTURE_H_
#include <cstdint>
#include <string>
#include <vector>
namespace hrx::loomify_gguf::testing {
// Explicit fixture data, independent of model vocabulary/rule resolution.
// Empty is intentional identity publication for raw numerical-only witnesses.
inline std::string StopFacts(const std::vector<int32_t> &ids) {
  std::string source = "config.def @loomify.publication.terminal_id = " +
                       std::to_string(ids.empty() ? 0 : ids.back()) +
                       " : i32\n";
  source += "config.def @loomify.publication.stop_count = " +
            std::to_string(ids.size()) + " : index\n";
  for (size_t i = 0; i < 64; ++i)
    source += "config.def @loomify.publication.stop_" + std::to_string(i) +
              " = " + std::to_string(i < ids.size() ? ids[i] : 0) + " : i32\n";
  return source;
}
} // namespace hrx::loomify_gguf::testing
#endif
