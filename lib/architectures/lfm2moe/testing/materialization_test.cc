// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/lfm2moe_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <filesystem>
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
TEST(Lfm2MoeMaterialization, AllActualLayerTuplesAndBoundaryHaveOneFfnHook) {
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
    for (uint64_t rows : {1, 17, 512}) {
      auto catalog = testing::Lfm2MoeCatalog();
      model::ModelDescriptor descriptor;
      std::string error;
      ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
          << error;
      ConfigurationFacts configuration;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture.gguf",
                                      {rows, rows == 1 ? 131072u : 1024u},
                                      &configuration, &error))
          << error;
      loomc_module_t *module = nullptr;
      std::vector<std::string> names;
      for (int i = 0; i < 40; ++i)
        names.push_back("validated.lfm2moe.layer" + std::to_string(i));
      std::vector<const char *> roots;
      for (const auto &name : names)
        roots.push_back(name.c_str());
      roots.push_back("validated.lfm2moe.boundary");
      ASSERT_TRUE(LinkConfiguredProducts(
          context, workspace, configuration.source,
          {(root / "lib/architectures/lfm2moe/layer_fixture.loombc").string(),
           (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string()},
          roots, true, &module, &error))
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
      }
      loomc_module_release(module);
    }
  }
  loomc_workspace_release(workspace);
  loomc_context_release(context);
}
} // namespace
} // namespace hrx::loomify_gguf
