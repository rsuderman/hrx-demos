// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures.h"
#include "gtest/gtest.h"

namespace hrx::loomify_gguf {
TEST(OrdinaryDecodeRegistry, OrdinaryOwnsBothRootsAndNativeAssociation) {
  const auto *entry = SelectArchitecture("decode_fixture");
  ASSERT_NE(entry, nullptr);
  ASSERT_EQ(entry->roots.size(), 10);
  EXPECT_STREQ(entry->roots[0], "generated.decode_fixture_epoch");
  EXPECT_STREQ(entry->roots[1], "generated.decode_fixture_decode_epoch");
  EXPECT_STREQ(entry->decode_root, entry->roots[1]);
}
TEST(OrdinaryDecodeRegistry,
     ExplicitOptOutKeepsSingleRootAndNoDecodeAssociation) {
  const auto *entry = SelectArchitecture("decode_fixture_default");
  ASSERT_NE(entry, nullptr);
  ASSERT_EQ(entry->roots.size(), 1);
  EXPECT_STREQ(entry->roots[0], "generated.decode_fixture_default_epoch");
  EXPECT_EQ(entry->decode_root, nullptr);
  EXPECT_EQ(SelectArchitecture("inkling2_loop"), nullptr);
}
} // namespace hrx::loomify_gguf
