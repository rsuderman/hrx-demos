// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/lfm2moe_fixture.h"
#include "lib/loomify/testing/publication_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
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

void CheckPublicEpoch(loomc_context_t *context, loomc_workspace_t *workspace,
                      const std::filesystem::path &runfiles,
                      const ConfigurationFacts &configuration,
                      const char *epoch_root) {
  const std::string source = configuration.source + testing::StopFacts({2, 4});
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    const auto product =
        runfiles / "lib/architectures/lfm2moe" /
        (bytecode ? "implementation.loombc" : "implementation_text.loom");
    const auto targets = runfiles / "lib/platforms/amdgpu/gfx11" /
                         (bytecode ? "targets.loombc" : "targets.loom");
    const auto projection =
        runfiles / "lib/platforms/amdgpu/gfx11/projection" /
        (bytecode ? "implementation.loombc" : "implementation_text.loom");
    loomc_module_t *raw_module = nullptr;
    std::string error;
    ASSERT_TRUE(LinkConfiguredProducts(
        context, workspace, source,
        {product.string(), targets.string(), projection.string(),
         (runfiles / "lib/platforms/amdgpu/gfx11" /
          (bytecode ? "attention_h128_implementation.loombc"
                    : "attention_h128_implementation_text.loom"))
             .string(),
         (runfiles /
          "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc")
             .string()},
        {epoch_root}, true, &raw_module, &error))
        << error;
    std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> module(
        raw_module, loomc_module_release);
    loomc_source_t *raw_text = nullptr;
    ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text)));
    std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> printed(
        raw_text, loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    EXPECT_NE(text.find(std::string("@") + epoch_root), std::string::npos);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa4_precise_bulk[") !=
            std::string::npos,
        std::string(epoch_root) == "generated.lfm2moe_epoch");
    EXPECT_NE(text.find("kernel.launch @llm.routing.sigmoid_bias_top4_kernel["),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @loomify_publish_epoch_id"),
              std::string::npos);
  }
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
    for (uint64_t rows : {1, 17, 64, 129, 512}) {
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
      if (rows == 1)
        CheckPublicEpoch(context, workspace, root, configuration,
                         "generated.lfm2moe_decode_epoch");
      if (rows == 17)
        CheckPublicEpoch(context, workspace, root, configuration,
                         "generated.lfm2moe_epoch");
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
           (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
           (root /
            "lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc")
               .string(),
           (root /
            "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc")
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
