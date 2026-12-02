// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/serving/testing/ordinary_prepare_harness.h"
#include "lib/loomify/testing/qwen3_fixture.h"
#include "gtest/gtest.h"

namespace hrx::loomify_gguf::testing {
namespace {
const OrdinaryPreparationCase kCase{
    "qwen3",
    +[]() { return Qwen3ShapeModelFacts(); },
    "lib/architectures/qwen3/generated_prepare.loom",
    "lib/architectures/qwen3/prepare_library.loombc",
    1024,
    28,
    1024,
    "generated.qwen3_epoch",
    "<|im_end|>",
    0,
    "generated.qwen3_decode_epoch"};

TEST(Qwen3PreparationTest, SingletonStagesSelectOneRowExecution) {
  CheckReturnedCommandStages(kCase);
}

TEST(Qwen3PreparationTest, CompleteRecordsRegistrationsAndNativeImports) {
  CheckPreparationRecords(kCase, {{1, 63},
                                  {2, 64},
                                  {8, 256},
                                  {17, 129},
                                  {128, 129},
                                  {129, 129},
                                  {512, 513}});
}

TEST(Qwen3PreparationTest, UnsupportedRequestsReachRealRequireImport) {
  CheckRejectedPreparationRequests(kCase);
}

TEST(Qwen3PreparationTest, MissingLiveConfigCannotLink) {
  CheckMissingPreparationConfig(kCase);
}

TEST(Qwen3PreparationTest, DifferentGeometryUsesSharedBuckets) {
  auto fallback = kCase;
  fallback.model = +[]() { return Qwen3ModelFacts(); };
  fallback.layers = 2;
  CheckPreparationRecords(fallback, {{1, 64},
                                     {2, 64},
                                     {3, 64},
                                     {64, 128},
                                     {96, 128},
                                     {256, 512},
                                     {512, 512}});
}
} // namespace
} // namespace hrx::loomify_gguf::testing
