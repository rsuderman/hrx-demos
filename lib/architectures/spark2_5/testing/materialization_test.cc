// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/publication_fixture.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/spark2_5_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>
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
class Spark25Materialization : public ::testing::TestWithParam<
                                   std::tuple<uint64_t, uint64_t, uint32_t>> {};
TEST_P(Spark25Materialization,
       LocalGlobalBlocksAndTiedUntiedHeadsUseGeneratedShapesAndTags) {
  const auto [hidden, rows, gate_tag] = GetParam();
  SCOPED_TRACE(std::to_string(hidden) + "/" + std::to_string(rows) + "/" +
               std::to_string(gate_tag));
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
  loomc_context_t *raw_context = nullptr;
  ASSERT_TRUE(Ok(
      loomc_context_create(&options, loomc_allocator_system(), &raw_context)));
  std::unique_ptr<loomc_context_t, decltype(&loomc_context_release)> context(
      raw_context, loomc_context_release);
  loomc_target_environment_release(environment);
  loomc_workspace_t *raw_workspace = nullptr;
  ASSERT_TRUE(Ok(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                        &raw_workspace)));
  std::unique_ptr<loomc_workspace_t, decltype(&loomc_workspace_release)>
      workspace(raw_workspace, loomc_workspace_release);
  auto catalog =
      testing::Spark25Catalog(hidden, 3, 16, 4, 10240, hidden == 2560);
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  // Two distinct local profiles and an independent full-history profile.
  descriptor.layers[0].rope_base = 10000;
  descriptor.layers[0].rope_width = 256;
  descriptor.layers[1].rope_base = 100000;
  descriptor.layers[1].rope_width = 128;
  descriptor.layers[2].attention_window = 0;
  descriptor.layers[2].rope_base = 2000000;
  descriptor.layers[2].rope_width = 64;
  if (gate_tag != 0) {
    for (auto &binding : descriptor.layers.at(1).tensors) {
      if (binding.role != "attention_gate")
        continue;
      binding.tensor.storage_type = gate_tag;
      ASSERT_TRUE(model::EncodedTensorByteSize(
          gate_tag, hidden, descriptor.layers.at(1).query_heads,
          &binding.tensor.byte_size));
    }
  }
  ConfigurationFacts configuration;
  ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture.gguf", {rows, 1024},
                                  &configuration, &error))
      << error;
  loomc_module_t *module = nullptr;
  ASSERT_TRUE(LinkConfiguredProducts(
      context.get(), workspace.get(),
      ::hrx::loomify_gguf::testing::StopFacts({1337}) + configuration.source +
          "config.def @spark2_5.publication.eos_id = 1337 : i32\n",
      {(root / "lib/architectures/spark2_5/layer_fixture.loombc").string(),
       (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
       (root / "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
           .string()},
      {"validated.spark2_5.layer0", "validated.spark2_5.layer1",
       "generated.spark2_5_epoch"},
      true, &module, &error))
      << "hidden=" << hidden << ", rows=" << rows << ": " << error;
  ASSERT_NE(module, nullptr);
  std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> linked(
      module, loomc_module_release);
  loomc_module_serialize_options_t serialization{};
  serialization.format = LOOMC_SOURCE_FORMAT_BYTECODE;
  loomc_source_t *raw_bytecode = nullptr;
  ASSERT_TRUE(Ok(loomc_module_serialize_to_source(
      linked.get(), &serialization, loomc_allocator_system(), &raw_bytecode)));
  std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> bytecode(
      raw_bytecode, loomc_source_release);
  EXPECT_GT(loomc_source_contents(bytecode.get()).data_length, 0u);

  // The route assertions need textual IR for each shape. Inspect the printed
  // module in memory and leave the full file-output check to one witness.
  loomc_source_t *raw_text = nullptr;
  ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
      linked.get(), nullptr, loomc_allocator_system(), &raw_text)));
  std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> text(
      raw_text, loomc_source_release);
  const auto bytes = loomc_source_contents(text.get());
  const std::string_view ir(reinterpret_cast<const char *>(bytes.data),
                            bytes.data_length);
  EXPECT_EQ(ir.find("kernel.launch @llm.platform.paired_projection[") !=
                std::string_view::npos,
            rows > 16);
  EXPECT_EQ(ir.find("kernel.launch @llm.platform.regular_projection.") !=
                std::string_view::npos,
            rows > 16);

  if (hidden == 1024 && rows == 17 && gate_tag == 14) {
    std::vector<std::string> source_launches;
    for (auto format :
         {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
      serialization.format = format;
      const auto path =
          std::filesystem::path(temporary) / (format == LOOMC_SOURCE_FORMAT_TEXT
                                                  ? "spark2_5-layer.loom"
                                                  : "spark2_5-layer.loombc");
      EXPECT_TRUE(Ok(loomc_module_serialize_to_path(
          linked.get(), &serialization, loomc_make_cstring_view(path.c_str()),
          loomc_allocator_system())));
      EXPECT_GT(std::filesystem::file_size(path), 0u);
      loomc_module_t *raw_reloaded = nullptr;
      loomc_result_t *raw_result = nullptr;
      ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
          context.get(), workspace.get(), loomc_make_cstring_view(path.c_str()),
          nullptr, loomc_allocator_system(), &raw_reloaded, &raw_result)));
      std::unique_ptr<loomc_result_t, decltype(&loomc_result_release)> result(
          raw_result, loomc_result_release);
      std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> reloaded(
          raw_reloaded, loomc_module_release);
      ASSERT_TRUE(result && loomc_result_succeeded(result.get()));
      ASSERT_NE(reloaded, nullptr);
      loomc_source_t *raw_ir = nullptr;
      ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
          reloaded.get(), nullptr, loomc_allocator_system(), &raw_ir)));
      std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)>
          reloaded_ir(raw_ir, loomc_source_release);
      const auto contents = loomc_source_contents(reloaded_ir.get());
      const std::string_view printed(
          reinterpret_cast<const char *>(contents.data), contents.data_length);
      constexpr std::string_view launch = "kernel.launch @";
      std::vector<std::string> launches;
      for (size_t offset = printed.find(launch);
           offset != std::string_view::npos;
           offset = printed.find(launch, offset)) {
        offset += launch.size();
        launches.emplace_back(printed.substr(
            offset, printed.find_first_of("[ (", offset) - offset));
      }
      ASSERT_FALSE(launches.empty());
      if (format == LOOMC_SOURCE_FORMAT_TEXT)
        source_launches = std::move(launches);
      else
        EXPECT_EQ(launches, source_launches);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Geometries, Spark25Materialization,
    ::testing::Combine(::testing::Values(1024u, 2560u),
                       ::testing::Values(1u, 8u, 17u, 64u, 129u, 512u),
                       ::testing::Values(0u, 6u, 8u, 12u, 13u, 14u)));
} // namespace
} // namespace hrx::loomify_gguf
