// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT

#include "lib/loomify/gguf_model_builder.h"
#include "lib/loomify/testing/public_builder_test_support.h"
#include "gtest/gtest.h"

#include <cstdlib>
#include <memory>
#include <string>

namespace hrx::loomify_gguf {
namespace {

TEST(PublicGgufBuilderLlama,
     MiniCpmConfiguresNumericallyWithDeclaredSingleEos) {
  const char *asset = std::getenv("LOOMIFY_TEST_MINICPM_GGUF");
  if (!asset)
    GTEST_SKIP() << "requires immutable MiniCPM numerical asset";
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  ASSERT_TRUE(GgufModelBuilder::Open(asset, &builder, &error)) << error;
  ASSERT_EQ(builder->descriptor().family, "llama");
  const auto &text = builder->text_metadata();
  uint64_t eos = UINT64_MAX;
  for (const auto &role : text.tokens)
    if (role.source_key == "tokenizer.ggml.eos_token_id")
      eos = role.id;
  ASSERT_NE(eos, UINT64_MAX);
  ASSERT_EQ(text.token_pieces.at(eos), "</s>");
  GgufBuildOptions options;
  options.prefill_capacity = 3;
  options.context_capacity = 64;
  std::unique_ptr<GgufConfiguration> configured;
  ASSERT_TRUE(builder->Configure(options, nullptr, &configured, &error))
      << error;
  ASSERT_TRUE(configured);
  for (const char *slot : {"terminal_id", "stop_0"}) {
    const auto expected = "config.def @loomify.publication." +
                          std::string(slot) + " = " + std::to_string(eos) +
                          " : i32\n";
    EXPECT_NE(configured->configuration_source().find(expected),
              std::string::npos);
  }
  ASSERT_TRUE(builder->publication_tokens());
  ASSERT_EQ(builder->publication_tokens()->raw_stops.size(), 3);
  for (const auto &stop : builder->publication_tokens()->raw_stops)
    EXPECT_EQ(stop.id, eos);
}

TEST(PublicGgufBuilderLlama, RealModuleOwnsItsLifetime) {
  testing::RunRealModuleLifecycle("LOOMIFY_TEST_GGUF", "llama", "llama");
}

TEST(PublicGgufBuilderLlama, HyperClovaXRealModuleOwnsItsLifetime) {
  testing::RunRealModuleLifecycle("LOOMIFY_TEST_HYPERCLOVAX_GGUF", "llama",
                                  "hyperclovax");
}

} // namespace
} // namespace hrx::loomify_gguf
