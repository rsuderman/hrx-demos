// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/gemma4_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <filesystem>
#include <string>
#include <fstream>
#include <iterator>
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
TEST(Gemma4Materialization,
     EveryActualTupleAndPhysicalRowCapacityUsePaddedAttention) {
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
  for (bool large : {false, true}) {
    for (uint32_t tag : {12, 30, 8}) {
      for (uint64_t rows : {1, 17, 512}) {
        if (tag != 12 && rows != 17)
          continue;
        const uint64_t hidden = large ? 5376 : 3840;
        auto catalog = testing::Gemma4DenseCatalog(large, tag);
        model::ModelDescriptor descriptor;
        std::string error;
        ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
            << error;
        descriptor.rope.proportional_pairs = 64;
        ConfigurationFacts configuration;
        ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture.gguf",
                                        {rows, rows == 1 ? 262144u : 1088u},
                                        &configuration, &error))
            << error;
        loomc_module_t *module = nullptr;
        std::vector<const char *> roots = {
            "validated.gemma4.layer0", "validated.gemma4.layer3",
            "validated.gemma4.layer5", "validated.gemma4.layer8",
            "validated.gemma4.ffn0",   "validated.gemma4.ffn3"};
        ASSERT_TRUE(LinkConfiguredProducts(
            context, workspace, configuration.source,
            {(root / "lib/architectures/gemma4/layer_fixture.loombc").string(),
             (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
             (root /
              "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
                 .string()},
            roots, true, &module, &error))
            << "hidden=" << hidden << ", rows=" << rows << ": " << error;
        ASSERT_NE(module, nullptr);
        for (auto format :
             {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
          loomc_module_serialize_options_t serialization{};
          serialization.format = format;
          const auto path =
              std::filesystem::path(temporary) /
              ("gemma4-layer-" + std::to_string(hidden) + "-" +
               std::to_string(rows) +
               (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc"));
          EXPECT_TRUE(Ok(loomc_module_serialize_to_path(
              module, &serialization, loomc_make_cstring_view(path.c_str()),
              loomc_allocator_system())));
          EXPECT_GT(std::filesystem::file_size(path), 0u);
          if (format == LOOMC_SOURCE_FORMAT_TEXT) {
            std::ifstream input(path);
            const std::string source((std::istreambuf_iterator<char>(input)),
                                     {});
            for (const char *expert : {"ffn_gate_inp", "ffn_gate_up_exps",
                                       "ffn_down_exps", "pre_ffw_norm_2"})
              EXPECT_EQ(source.find(expert), std::string::npos) << expert;
            EXPECT_NE(source.find("ffn_gate.weight"), std::string::npos);
          }
        }
        loomc_module_release(module);
      }
    }
  }
  loomc_workspace_release(workspace);
  loomc_context_release(context);
}
} // namespace
} // namespace hrx::loomify_gguf
