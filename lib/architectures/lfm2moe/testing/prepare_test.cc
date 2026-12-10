// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/serving/testing/ordinary_prepare_harness.h"
#include "lib/loomify/testing/lfm2moe_fixture.h"
#include <gtest/gtest.h>
namespace hrx::loomify_gguf::testing {
namespace {
const OrdinaryPreparationCase kCase{
    "lfm2moe",
    +[]() {
      model::ModelDescriptor m;
      std::string error;
      if (!model::LoadModelDescriptor(Lfm2MoeCatalog(), &m, &error))
        std::abort();
      return m;
    },
    "lib/architectures/lfm2moe/generated_prepare.loom",
    "lib/architectures/lfm2moe/prepare_library.loombc",
    2048,
    10,
    512,
    "generated.lfm2moe_epoch",
    "<|im_end|>",
    30 * 2 * 2048 * 4,
    "generated.lfm2moe_decode_epoch"};
TEST(Lfm2MoePreparation, SingletonStagesSelectOneRowExecution) {
  CheckReturnedCommandStages(kCase);
}

TEST(Lfm2MoePreparation, RetainedHistoryPrecedesDisjointKvPlanes) {
  CheckPreparationRecords(
      kCase, {{1, 64}, {8, 256}, {17, 256}, {128, 512}, {1, 131072}});
}
TEST(Lfm2MoePreparation, RejectsCheckpointsAndUnsupportedRequests) {
  CheckRejectedPreparationRequests(kCase);
}
TEST(Lfm2MoePreparation, MissingLiveFactsReject) {
  CheckMissingPreparationConfig(kCase);
}
} // namespace
} // namespace hrx::loomify_gguf::testing
