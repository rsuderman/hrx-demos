// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/lfm2_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
namespace hrx::loomify_gguf {
namespace {
bool Ok(loomc_status_t status) {
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    const auto message = loomc_status_message(status);
    ADD_FAILURE() << std::string(message.data, message.size);
  }
  loomc_status_free(status);
  return ok;
}
TEST(Lfm2Materialization, ConvAndH64AttentionBlocksUseExactMixedFormats) {
  const char *runfiles = std::getenv("TEST_SRCDIR");
  const char *workspace_name = std::getenv("TEST_WORKSPACE");
  const char *temporary = std::getenv("TEST_TMPDIR");
  ASSERT_TRUE(runfiles && workspace_name && temporary);
  const auto root = std::filesystem::path(runfiles) / workspace_name;
  loomc_target_environment_t *environment = nullptr;
  ASSERT_TRUE(Ok(loomc_target_environment_create_amdgpu(
      loomc_allocator_system(), &environment)));
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *context = nullptr;
  ASSERT_TRUE(
      Ok(loomc_context_create(&options, loomc_allocator_system(), &context)));
  loomc_target_environment_release(environment);
  loomc_workspace_t *workspace = nullptr;
  ASSERT_TRUE(Ok(
      loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace)));
  for (uint64_t hidden : {2048}) {
    for (uint64_t rows : {1, 8, 17, 64, 129, 512}) {
      auto catalog = testing::Lfm2Catalog();
      model::ModelDescriptor descriptor;
      std::string error;
      ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
          << error;
      ConfigurationFacts configuration;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture.gguf",
                                      {rows, rows > 256 ? rows : 256},
                                      &configuration, &error))
          << error;
      loomc_module_t *module = nullptr;
      ASSERT_TRUE(LinkConfiguredProducts(
          context, workspace, configuration.source,
          {(root / "lib/architectures/lfm2/layer_fixture.loombc").string(),
           (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
           (root /
            "lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc")
               .string(),
           (root /
            "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc")
               .string(),
           (root /
            "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
               .string()},
          {"validated.lfm2.layer0", "validated.lfm2.layer1",
           "validated.lfm2.layer2", "validated.lfm2.layer8",
           "validated.lfm2.layer14", "validated.lfm2.conv_attention_conv"},
          true, &module, &error))
          << "hidden=" << hidden << ", rows=" << rows << ": " << error;
      ASSERT_NE(module, nullptr);
      for (auto format :
           {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
        loomc_module_serialize_options_t serialization{};
        serialization.format = format;
        const auto path =
            std::filesystem::path(temporary) /
            ("lfm2-layer-" + std::to_string(hidden) + "-" +
             std::to_string(rows) +
             (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc"));
        EXPECT_TRUE(Ok(loomc_module_serialize_to_path(
            module, &serialization, loomc_make_cstring_view(path.c_str()),
            loomc_allocator_system())));
        EXPECT_GT(std::filesystem::file_size(path), 0u);
        if (format == LOOMC_SOURCE_FORMAT_TEXT) {
          std::ifstream stream(path);
          const std::string ir((std::istreambuf_iterator<char>(stream)), {});
          EXPECT_EQ(
              ir.find(
                  "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa4_precise_bulk[") !=
                  std::string::npos,
              rows > 16);
          EXPECT_EQ(ir.find("kernel.launch @llm.platform.paired_projection[") !=
                        std::string::npos,
                    rows > 16);
          EXPECT_EQ(
              ir.find("kernel.launch @llm.platform.regular_projection.") !=
                  std::string::npos,
              rows > 16);
        }
      }
      loomc_module_release(module);
    }
  }
  loomc_workspace_release(workspace);
  loomc_context_release(context);
}
} // namespace
} // namespace hrx::loomify_gguf
