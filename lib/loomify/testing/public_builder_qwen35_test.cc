// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/public_builder_test_support.h"
#include "gtest/gtest.h"

namespace hrx::loomify_gguf {
namespace {

TEST(PublicGgufBuilderQwen35, RealModuleOwnsItsLifetime) {
  testing::RunRealModuleLifecycle("LOOMIFY_TEST_QWEN_GGUF", "qwen35", "qwen35");
}

} // namespace
} // namespace hrx::loomify_gguf
