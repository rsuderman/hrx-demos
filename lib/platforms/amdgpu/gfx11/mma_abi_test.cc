// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "gtest/gtest.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

std::string Read(const fs::path &path) {
  std::ifstream stream(path);
  EXPECT_TRUE(stream) << path;
  return {std::istreambuf_iterator<char>(stream), {}};
}

fs::path Root() {
  return fs::path(std::getenv("TEST_SRCDIR")) / std::getenv("TEST_WORKSPACE") /
         "lib/platforms/amdgpu/gfx11";
}

TEST(MmaAbi, OwnsEveryHardwareMma) {
  std::vector<std::string> owners;
  for (const auto &entry : fs::recursive_directory_iterator(Root())) {
    if (entry.path().extension() == ".loom" &&
        Read(entry.path()).find("vector.mma") != std::string::npos)
      owners.push_back(entry.path().filename().generic_string());
  }
  EXPECT_EQ(owners, (std::vector<std::string>{"wmma_abi.loom"}));
}

TEST(MmaAbi, OwnsEveryOperandFragment) {
  std::vector<std::string> owners;
  for (const auto &entry : fs::recursive_directory_iterator(Root())) {
    if (entry.path().extension() != ".loom")
      continue;
    const auto source = Read(entry.path());
    if (source.find("vector.fragment<lhs>") != std::string::npos ||
        source.find("vector.fragment<rhs>") != std::string::npos ||
        source.find("vector.fragment.load<lhs>") != std::string::npos ||
        source.find("vector.fragment.load<rhs>") != std::string::npos)
      owners.push_back(entry.path().filename().generic_string());
  }
  EXPECT_EQ(owners, (std::vector<std::string>{"wmma_abi.loom"}));
}

TEST(MmaAbi, DoesNotPublishHardwareFragmentCarriers) {
  const auto provider = Read(Root() / "wmma_abi.loom");
  EXPECT_EQ(provider.find("@llm.platform.mma.i8.load_lhs"), std::string::npos);
  EXPECT_EQ(provider.find("@llm.platform.mma.i8.load_rhs"), std::string::npos);
  EXPECT_EQ(provider.find("public inline @llm.platform.mma.i8_i32x8.raw"),
            std::string::npos);
  EXPECT_NE(provider.find("@llm.platform.mma.i8_i32x8.vv2"), std::string::npos);
}

TEST(MmaAbi, KeepsExactProcessorOutOfGenericTargets) {
  const auto generic = Read(Root() / "targets.loom");
  const auto tuned = Read(Root() / "targets_gfx1151.loom");
  EXPECT_EQ(generic.find("gfx1151"), std::string::npos);
  EXPECT_NE(tuned.find("amdgpu.target<gfx1151> "
                       "@llm.platform.target.tuned_wave32"),
            std::string::npos);
}
} // namespace
