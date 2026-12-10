// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "tools/model/testing/d1_fixture.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <gtest/gtest.h>
namespace hrx::loomify_gguf {
namespace {
bool Ok(loomc_status_t status) {
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    auto message = loomc_status_message(status);
    ADD_FAILURE() << std::string(message.data, message.size);
  }
  loomc_status_free(status);
  return ok;
}
TEST(D1Materialization,
     CompleteCohortAndSelectedBlocksHaveClosedSourceAndBytecode) {
  const auto *runfiles = std::getenv("TEST_SRCDIR");
  const auto *workspace_name = std::getenv("TEST_WORKSPACE");
  const auto *temporary = std::getenv("TEST_TMPDIR");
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
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(model::testing::D1Catalog(),
                                         &descriptor, &error))
      << error;
  for (uint64_t rows : {1, 17, 64, 129, 512}) {
    ConfigurationFacts configuration;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture.gguf", {1, rows},
                                    &configuration, &error))
        << error;
    for (const char *product :
         {"layer_fixture_text.loom", "layer_fixture.loombc"}) {
      loomc_module_t *module = nullptr;
      ASSERT_TRUE(LinkConfiguredProducts(
          context, workspace, configuration.source,
          {(root / "lib/architectures/d1" / product).string(),
           (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
           (root /
            "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
               .string()},
          {"generated.d1_decide", "validated.d1.attention22",
           "validated.d1.pre_norm22", "validated.d1.post_norm22",
           "validated.d1.mixer0", "validated.d1.mixer2", "validated.d1.mixer4",
           "validated.d1.mixer22", "validated.d1.mixer23",
           "validated.d1.layer0", "validated.d1.layer2", "validated.d1.layer4",
           "validated.d1.layer22", "validated.d1.layer23",
           "validated.d1.attention2", "validated.d1.attention4",
           "validated.d1.conv0", "validated.d1.ffn0", "validated.d1.head"},
          true, &module, &error))
          << "R=" << rows << ", " << product << ": " << error;
      ASSERT_NE(module, nullptr);
      for (auto format :
           {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
        loomc_module_serialize_options_t serialize{};
        serialize.format = format;
        const auto path =
            std::filesystem::path(temporary) /
            ("d1-r" + std::to_string(rows) + "-" + product +
             (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc"));
        EXPECT_TRUE(Ok(loomc_module_serialize_to_path(
            module, &serialize, loomc_make_cstring_view(path.c_str()),
            loomc_allocator_system())));
        EXPECT_GT(std::filesystem::file_size(path), 0u);
        if (format == LOOMC_SOURCE_FORMAT_TEXT) {
          std::ifstream stream(path);
          const std::string ir((std::istreambuf_iterator<char>(stream)), {});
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
