// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures.h"
#include "gtest/gtest.h"

namespace hrx::loomify_gguf {
namespace internal {
bool EmitDecodeFixture(const model::ModelDescriptor &, const std::string &,
                       const ConfigurationSettings &settings,
                       ConfigurationFacts *out, std::string *) {
  out->specialized_decode = settings.token_capacity > 1;
  return true;
}
bool EmitDecodeFixtureDefault(const model::ModelDescriptor &,
                              const std::string &,
                              const ConfigurationSettings &,
                              ConfigurationFacts *out, std::string *) {
  out->specialized_decode = false;
  return true;
}
} // namespace internal
TEST(OrdinaryDecodeRegistry, OrdinaryOwnsBothRootsAndNativeAssociation) {
  const auto *entry = SelectArchitecture("decode_fixture");
  ASSERT_NE(entry, nullptr);
  ASSERT_EQ(entry->roots.size(), 10);
  EXPECT_STREQ(entry->roots[0], "generated.decode_fixture_epoch");
  EXPECT_STREQ(entry->roots[1], "generated.decode_fixture_decode_epoch");
  EXPECT_STREQ(entry->decode_root, entry->roots[1]);
  for (uint64_t capacity : {1u, 128u, 512u}) {
    ConfigurationSettings settings;
    settings.token_capacity = capacity;
    ConfigurationFacts facts;
    ASSERT_TRUE(entry->emit_configuration({}, "", settings, &facts, nullptr));
    EXPECT_EQ(facts.specialized_decode, capacity > 1);
  }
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
