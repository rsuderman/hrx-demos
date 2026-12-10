// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

#include "gtest/gtest.h"
#include "lib/loomify/testing/prepare_vm.h"

namespace hrx::loomify_gguf::testing {
namespace {

TEST(TablePlacementTest, ChoosesReachedRootAndParameterBinding) {
  constexpr int64_t GiB = 1LL << 30;
  constexpr int64_t kv128k = 131072 * 32768LL;
  constexpr int64_t kv1m = 1048576 * 32768LL;
  constexpr int64_t max = std::numeric_limits<int64_t>::max();
  struct Trial {
    const char *name;
    const char *mode;
    int64_t budget, backbone, table, scratch, requested_kv;
    bool resident;
  };
  const Trial trials[] = {
      {"48 GiB at 128K", "auto", 48 * GiB, 35 * GiB, 20 * GiB, GiB, kv128k,
       false},
      {"88 GiB at 128K", "auto", 88 * GiB, 35 * GiB, 20 * GiB, GiB, kv128k,
       true},
      {"88 GiB at 1M exact", "auto", 88 * GiB, 35 * GiB, 20 * GiB, GiB, kv1m,
       true},
      {"88 GiB at 1M one byte over", "auto", 88 * GiB, 35 * GiB, 20 * GiB,
       GiB + 1, kv1m, false},
      {"floor dominates small request", "auto", 63 * GiB, 35 * GiB, 20 * GiB,
       GiB, kv128k, false},
      {"sum cannot wrap", "auto", max, max - 8 * GiB, max, max, kv128k, false},
      {"unknown budget", "", 0, 35 * GiB, 20 * GiB, GiB, kv128k, false},
      {"force resident", "resident", 0, 35 * GiB, 20 * GiB, GiB, kv128k, true},
      {"force file", "file", 88 * GiB, 35 * GiB, 20 * GiB, GiB, kv128k, false},
  };
  for (bool bytecode : {false, true}) {
    const std::string path = std::string(std::getenv("TEST_SRCDIR")) + "/" +
                             std::getenv("TEST_WORKSPACE") +
                             "/lib/programs/tables/testing/placement_prepare_" +
                             (bytecode ? "bc.loombc" : "text.loom");
    for (const auto &trial : trials) {
      SCOPED_TRACE(trial.name);
      SCOPED_TRACE(bytecode);
      PreparationRequest request;
      request.weights = trial.mode;
      request.context = trial.budget;
      request.pool = trial.backbone;
      request.rows = trial.table;
      request.pins = trial.scratch;
      request.span_capacity = trial.requested_kv;
      PreparationObservation observed;
      std::string error;
      ASSERT_TRUE(
          RunPreparationFromPath(path, bytecode, request, &observed, &error))
          << error;
      ASSERT_EQ(observed.stages.size(), 1u);
      EXPECT_EQ(observed.stages.front().root,
                trial.resident ? "resident" : "file");
      EXPECT_EQ(observed.parameters.size(), trial.resident ? 1u : 0u);
    }
  }
}

} // namespace
} // namespace hrx::loomify_gguf::testing
