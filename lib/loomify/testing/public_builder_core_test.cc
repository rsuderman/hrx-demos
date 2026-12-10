// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Ordinary client: only the supported builder header exposes product APIs.

#include "lib/loomify/gguf_model_builder.h"
#include "lib/loomify/testing/package_buffer_vm.h"
#include "lib/loomify/testing/public_builder_test_support.h"
#include "lib/loomify/testing/split_gguf_fixture.h"
#include "gtest/gtest.h"
#include "loomc/source.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hrx::loomify_gguf {
namespace {

TEST(PublicGgufBuilderCore,
     CompleteSplitNumericalSourceAndBytecodeRetainIdentity) {
  const auto scratch =
      std::filesystem::path(std::getenv("TEST_TMPDIR")) / "split-numerical";
  for (unsigned count : {2u, 3u}) {
    std::vector<std::string> paths;
    std::vector<std::pair<std::string, float>> markers;
    ASSERT_TRUE(testing::TinySplitGguf(scratch / std::to_string(count), count,
                                       &paths, &markers));
    std::string error;
    std::unique_ptr<GgufModelBuilder> builder;
    EXPECT_FALSE(GgufModelBuilder::Open(paths[0], &builder, &error));
    ASSERT_TRUE(GgufModelBuilder::OpenSplit(paths, &builder, &error)) << error;
    const auto *saved = builder.get();
    auto swapped = paths;
    std::swap(swapped[0], swapped[1]);
    EXPECT_FALSE(GgufModelBuilder::OpenSplit(swapped, &builder, &error));
    EXPECT_EQ(builder.get(), saved);
    for (const auto &layer : builder->descriptor().layers)
      for (const auto &binding : layer.tensors) {
        const auto &tensor = binding.tensor;
        EXPECT_EQ(
            tensor.source_asset,
            std::filesystem::canonical(paths[tensor.source_member]).string());
        EXPECT_EQ(tensor.source_header_sha256.size(), 64u);
      }
    GgufBuildOptions options;
    options.library_root = (std::filesystem::path(std::getenv("TEST_SRCDIR")) /
                            std::getenv("TEST_WORKSPACE"))
                               .string();
    options.prefill_capacity = 8;
    std::unique_ptr<GgufConfiguration> config;
    ASSERT_TRUE(builder->ConfigureNumerical(options, &config, &error)) << error;
    EXPECT_FALSE(config->has_package_configuration());
    loomc_context_t *raw_context = nullptr;
    ASSERT_TRUE(testing::CreateContext(&raw_context));
    std::unique_ptr<loomc_context_t, decltype(&loomc_context_release)> context(
        raw_context, loomc_context_release);
    loomc_workspace_t *raw_workspace = nullptr;
    ASSERT_TRUE(testing::Ok(loomc_workspace_create(
        nullptr, loomc_allocator_system(), &raw_workspace)));
    std::unique_ptr<loomc_workspace_t, decltype(&loomc_workspace_release)>
        workspace(raw_workspace, loomc_workspace_release);
    std::unique_ptr<BuiltGgufModule> module;
    ASSERT_TRUE(
        config->BuildModule(context.get(), workspace.get(), &module, &error))
        << error;
    for (auto format :
         {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
      const auto output =
          scratch /
          (std::to_string(count) +
           (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc"));
      ASSERT_TRUE(module->WriteModule(output.string(), format, &error))
          << error;
      std::string identity;
      ASSERT_TRUE(testing::InvokePackageBuffer(
          output.string(), "loomify.source_identity", false, &identity, &error))
          << error;
      EXPECT_NE(identity.find("sha256-header"), std::string::npos);
      EXPECT_NE(identity.find("local_offset"), std::string::npos);
      for (const auto &path : paths)
        EXPECT_NE(identity.find(path), std::string::npos);
    }
    // Existing configurations/modules retain snapshots, independently of
    // builder lifetime.
    builder.reset();
    config.reset();
    std::ofstream changed(paths.back(), std::ios::binary | std::ios::app);
    changed.put('x');
    changed.close();
    const auto rejected = scratch / (std::to_string(count) + "-changed.loom");
    EXPECT_FALSE(module->WriteModule(rejected.string(),
                                     LOOMC_SOURCE_FORMAT_TEXT, &error));
    EXPECT_FALSE(std::filesystem::exists(rejected));
  }
}

TEST(PublicGgufBuilderCore, InvalidOpenPreservesExistingOutput) {
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  EXPECT_FALSE(GgufModelBuilder::Open("", &builder, &error));
  EXPECT_FALSE(builder);
  EXPECT_FALSE(error.empty());
  EXPECT_FALSE(GgufModelBuilder::Open("/nonexistent-loomify-test.gguf",
                                      &builder, nullptr));
}

TEST(PublicGgufBuilderCore, MissingArchitectureProductReportsConcretePath) {
  const auto scratch = std::filesystem::path(std::getenv("TEST_TMPDIR")) /
                       "missing-architecture-product";
  std::vector<std::string> paths;
  std::vector<std::pair<std::string, float>> markers;
  ASSERT_TRUE(testing::TinySplitGguf(scratch / "fixture", 2, &paths, &markers));
  std::string error;
  std::unique_ptr<GgufModelBuilder> builder;
  ASSERT_TRUE(GgufModelBuilder::OpenSplit(paths, &builder, &error)) << error;

  const auto root = std::filesystem::path(std::getenv("TEST_SRCDIR")) /
                    std::getenv("TEST_WORKSPACE");
  const auto sparse_root = scratch / "sparse-products";
  const auto architecture_path =
      std::filesystem::path("lib/architectures/qwen3/implementation.loombc");
  std::filesystem::create_directories(
      (sparse_root / architecture_path).parent_path());
  std::filesystem::copy_file(root / architecture_path,
                             sparse_root / architecture_path);
  GgufBuildOptions options;
  options.library_root = sparse_root.string();
  options.prefill_capacity = 8;
  std::unique_ptr<GgufConfiguration> config;
  ASSERT_TRUE(builder->ConfigureNumerical(options, &config, &error)) << error;
  loomc_context_t *raw_context = nullptr;
  ASSERT_TRUE(testing::CreateContext(&raw_context));
  std::unique_ptr<loomc_context_t, decltype(&loomc_context_release)> context(
      raw_context, loomc_context_release);
  loomc_workspace_t *raw_workspace = nullptr;
  ASSERT_TRUE(testing::Ok(loomc_workspace_create(
      nullptr, loomc_allocator_system(), &raw_workspace)));
  std::unique_ptr<loomc_workspace_t, decltype(&loomc_workspace_release)>
      workspace(raw_workspace, loomc_workspace_release);
  std::unique_ptr<BuiltGgufModule> module;
  EXPECT_FALSE(
      config->BuildModule(context.get(), workspace.get(), &module, &error));
  EXPECT_FALSE(module);
  EXPECT_NE(error.find("lib/platforms/amdgpu/gfx11/targets.loombc"),
            std::string::npos)
      << error;

  constexpr std::array<const char *, 6> platform_products{
      "lib/platforms/amdgpu/gfx11/targets.loombc",
      "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
      "lib/platforms/amdgpu/gfx11/projection/implementation.loombc",
      "lib/platforms/amdgpu/gfx11/attention_h256_implementation.loombc",
      "lib/platforms/amdgpu/gfx11/attention_h512_implementation.loombc",
      "lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc"};
  for (auto index : {0, 1, 2, 5}) {
    const auto path = std::filesystem::path(platform_products[index]);
    std::filesystem::create_directories((sparse_root / path).parent_path());
    std::filesystem::copy_file(root / path, sparse_root / path);
    if (index != 2)
      continue;
    bool unavailable = false;
    bool internal = false;
    EXPECT_FALSE(config->BuildModule(context.get(), workspace.get(), &module,
                                     &error, &unavailable, &internal));
    EXPECT_FALSE(module);
    EXPECT_TRUE(unavailable);
    EXPECT_FALSE(internal);
    EXPECT_NE(error.find(platform_products[5]), std::string::npos) << error;
  }
  ASSERT_TRUE(
      config->BuildModule(context.get(), workspace.get(), &module, &error))
      << error;
  module.reset();

  options.selective_platform_products = false;
  ASSERT_TRUE(builder->ConfigureNumerical(options, &config, &error)) << error;
  bool unavailable = false;
  EXPECT_FALSE(config->BuildModule(context.get(), workspace.get(), &module,
                                   &error, &unavailable));
  EXPECT_TRUE(unavailable);
  EXPECT_NE(error.find(platform_products[3]), std::string::npos) << error;

  const auto platform_root = scratch / "platform-only";
  for (const char *product : platform_products) {
    const auto path = std::filesystem::path(product);
    std::filesystem::create_directories((platform_root / path).parent_path());
    std::filesystem::copy_file(root / path, platform_root / path);
  }
  options.library_root = platform_root.string();
  std::unique_ptr<GgufConfiguration> missing_architecture;
  ASSERT_TRUE(
      builder->ConfigureNumerical(options, &missing_architecture, &error))
      << error;
  EXPECT_FALSE(missing_architecture->BuildModule(context.get(), workspace.get(),
                                                 &module, &error));
  EXPECT_FALSE(module);
  EXPECT_NE(error.find("lib/architectures/qwen3/implementation.loombc"),
            std::string::npos)
      << error;
}

} // namespace
} // namespace hrx::loomify_gguf
