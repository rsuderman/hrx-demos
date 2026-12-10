// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "tools/model/dflash_descriptor.h"

#include "gtest/gtest.h"
#include <cstdlib>
#include <memory>

namespace hrx::model {
namespace {

bool ReadCatalog(const char *path, GgufCatalog *out, std::string *error) {
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  if (!file || std::setvbuf(file.get(), nullptr, _IONBF, 0))
    return false;
  return ReadGgufCatalog(file.get(), out, error);
}

TEST(DFlashDescriptor, RealSidecarGeometryAndMalformedAttachment) {
  const char *target_path = std::getenv("LOOMIFY_DFLASH_TEST_TARGET");
  const char *draft_path = std::getenv("LOOMIFY_DFLASH_TEST_DRAFT");
  if (!target_path || !draft_path)
    GTEST_SKIP() << "Set explicit local target and sidecar GGUF paths";
  std::string error;
  GgufCatalog target_catalog, draft_catalog;
  ASSERT_TRUE(ReadCatalog(target_path, &target_catalog, &error)) << error;
  ASSERT_TRUE(ReadCatalog(draft_path, &draft_catalog, &error)) << error;
  ModelDescriptor target;
  ASSERT_TRUE(LoadModelDescriptor(target_catalog, &target, &error)) << error;
  DFlashDescriptor draft;
  ASSERT_TRUE(LoadDFlashDescriptor(draft_catalog, target, &draft, &error))
      << error;
  EXPECT_EQ(draft.embedding_width, target.embedding_width);
  EXPECT_EQ(draft.vocabulary_size, target.vocabulary_size);
  EXPECT_EQ(draft.proposal_rows, 8);
  EXPECT_EQ(draft.mask_token, 248070);
  EXPECT_EQ(draft.selector_top_k, 16);
  EXPECT_EQ(draft.target_layers, (std::vector<uint64_t>{6, 20, 34, 48, 62}));
  ASSERT_EQ(draft.layers.size(), 5);
  EXPECT_TRUE(draft.layers[0].sliding);
  EXPECT_FALSE(draft.layers[0].causal);

  auto invalid = draft_catalog;
  invalid.tensors.pop_back();
  EXPECT_FALSE(LoadDFlashDescriptor(invalid, target, &draft, &error));
  EXPECT_NE(error.find("missing required tensor"), std::string::npos);
  EXPECT_EQ(draft.layers.size(), 5);

  invalid = draft_catalog;
  invalid.tensors.back().absolute_offset += 1;
  invalid.tensors.back().byte_size -= 1;
  EXPECT_FALSE(LoadDFlashDescriptor(invalid, target, &draft, &error));
  EXPECT_NE(error.find("encoded extent mismatch"), std::string::npos);

  target.vocabulary_size -= 1;
  EXPECT_FALSE(LoadDFlashDescriptor(draft_catalog, target, &draft, &error));
  EXPECT_NE(error.find("vocabulary size"), std::string::npos);
}

TEST(DFlashDescriptor, MalformedArchitecturePreservesResult) {
  ModelDescriptor target;
  DFlashDescriptor output{};
  output.proposal_rows = 7;
  GgufCatalog catalog;
  catalog.architecture = "qwen35";
  std::string error;
  EXPECT_FALSE(LoadDFlashDescriptor(catalog, target, &output, &error));
  EXPECT_EQ(output.proposal_rows, 7);
  EXPECT_NE(error.find("architecture"), std::string::npos);
}

} // namespace
} // namespace hrx::model
