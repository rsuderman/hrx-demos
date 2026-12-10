// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/public_builder_test_support.h"
#include "gtest/gtest.h"

namespace hrx::loomify_gguf {
namespace {

TEST(PublicGgufBuilderGemma3, RealModuleOwnsItsLifetime) {
  testing::RunRealModuleLifecycle("LOOMIFY_TEST_GEMMA_GGUF", "gemma3",
                                  "gemma3");
}

} // namespace
} // namespace hrx::loomify_gguf
