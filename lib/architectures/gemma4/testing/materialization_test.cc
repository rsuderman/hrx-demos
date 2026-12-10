// Copyright 2026 AMD ROCm™ Software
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
  for (int profile : {-1, 0, 1, 2, 3, 4}) {
    const bool large = profile == 1;
    for (uint32_t tag : {12, 30, 8}) {
      for (uint64_t rows : {1, 17, 64, 129, 512})
        for (bool late_pool : {false, true}) {
          if ((profile == -1 && (tag != 12 || late_pool)) ||
              (profile != -1 && rows == 64))
            continue;
          if (late_pool && (tag != 12 || rows != 17))
            continue;
          if ((tag != 12 && rows != 17) || (profile >= 2 && tag != 12))
            continue;
          const uint64_t hidden = large ? 5376 : 3840;
          auto catalog = profile == -1 ? testing::Gemma4Catalog()
                         : profile < 2 ? testing::Gemma4DenseCatalog(large, tag)
                                       : testing::Gemma4LayerInputCatalog(
                                             profile == 2, profile != 4);
          model::ModelDescriptor descriptor;
          std::string error;
          ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
              << error;
          descriptor.rope.proportional_pairs = 64;
          ConfigurationFacts configuration;
          ConfigurationSettings settings{rows, rows == 1 ? 262144u : 1088u};
          if (late_pool)
            settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
          ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture.gguf", settings,
                                          &configuration, &error))
              << error;
          loomc_module_t *module = nullptr;
          std::vector<const char *> roots = {
              "validated.gemma4.layer0", "validated.gemma4.layer3",
              "validated.gemma4.layer5", "validated.gemma4.layer8",
              "validated.gemma4.ffn0",   "validated.gemma4.ffn3"};
          if (profile >= 2) {
            roots = {"validated.gemma4.layer_inputs0",
                     "validated.gemma4.layer_inputs_last",
                     "validated.gemma4.ffn0", "validated.gemma4.ffn3"};
            roots.push_back("validated.gemma4.ple_prepare");
            roots.push_back("validated.gemma4.ple_inject0");
            roots.push_back("validated.gemma4.ple_last");
            roots.push_back("validated.gemma4.consumer24");
            roots.push_back("validated.gemma4.consumer29");
          }
          std::vector<std::pair<const char *, uint64_t>> probes;
          if (late_pool) {
            probes = {{"pool_first", 0},
                      {"pool_last", descriptor.layers.size() - 1}};
            if (profile >= 2)
              probes.push_back({"pool_shared", profile == 2 ? 15u : 24u});
            for (const auto &[name, layer] : probes) {
              roots.push_back(name);
              configuration.source +=
                  "func.def public @" + std::string(name) +
                  "() -> (index, index, index, index) {\n %layer = index.constant " +
                  std::to_string(layer) +
                  " : index\n %b, %k, %v, %p = func.call pure @loomify.config.layer_cache_geometry(%layer) : (index) -> (index, index, index, index)\n func.return %b, %k, %v, %p : index, index, index, index\n}\n";
            }
          }
          ASSERT_TRUE(LinkConfiguredProducts(
              context, workspace, configuration.source,
              {(root / "lib/architectures/gemma4/layer_fixture.loombc")
                   .string(),
               (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
               (root /
                "lib/platforms/amdgpu/gfx11/attention_h512_implementation.loombc")
                   .string(),
               (root /
                "lib/platforms/amdgpu/gfx11/attention_paged16_implementation.loombc")
                   .string(),
               (root /
                "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
                   .string()},
              roots, true, &module, &error, nullptr, nullptr,
              configuration.runtime_pool_defaults))
              << "hidden=" << hidden << ", rows=" << rows << ": " << error;
          ASSERT_NE(module, nullptr);
          if (late_pool)
            for (const auto *pool : {"4096", "74880"})
              ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
                  context, workspace, module,
                  {{"loomify.attention.pool_capacity", pool}}, &error))
                  << error;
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
            if (late_pool)
              for (uint64_t pool : {4096u, 74880u}) {
                loomc_module_t *bound = nullptr;
                ASSERT_TRUE(LinkConfiguredProducts(
                    context, workspace,
                    "config.def @loomify.attention.pool_capacity = " +
                        std::to_string(pool) + " : index\n",
                    {path.string()}, roots, true, &bound, &error))
                    << error;
                loomc_source_t *text = nullptr;
                ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
                    bound, nullptr, loomc_allocator_system(), &text)));
                const auto bytes = loomc_source_contents(text);
                const std::string source(
                    reinterpret_cast<const char *>(bytes.data),
                    bytes.data_length);
                // Independent first/last/shared owner expectations. Each
                // serving view ends at its owner's V plane; the full arena
                // remains in preparation. Binding either pool must specialize
                // exact offsets.
                const uint64_t width = profile == 0   ? 2048
                                       : profile == 1 ? 4096
                                       : profile == 2 ? 512
                                                      : 1024;
                for (const auto &[name, layer] : probes) {
                  uint64_t owner = layer;
                  if (profile >= 2 && layer >= (profile == 2 ? 15u : 24u))
                    owner = std::string(name) == "pool_last"
                                ? (profile == 2 ? 14 : 23)
                                : (profile == 2 ? 13 : 22);
                  const auto begin = source.find("@" + std::string(name) + "(");
                  ASSERT_NE(begin, std::string::npos);
                  const auto body =
                      source.substr(begin, source.find('}', begin) - begin);
                  const uint64_t stride = pool * width * 2,
                                 key = 1284 + 2 * owner * stride,
                                 value = key + stride;
                  for (uint64_t expected : {pool, key, value, value + stride})
                    EXPECT_NE(body.find("index.constant " +
                                        std::to_string(expected) + " : index"),
                              std::string::npos)
                        << body;
                  EXPECT_EQ(body.find("config.get"), std::string::npos) << body;
                }
                loomc_source_release(text);
                loomc_module_release(bound);
              }
            if (format == LOOMC_SOURCE_FORMAT_TEXT || !late_pool) {
              std::string source;
              if (late_pool) {
                std::ifstream input(path);
                source.assign((std::istreambuf_iterator<char>(input)), {});
              } else {
                // Reparse both actual generated forms before checking selected
                // local/global and shared-read routes, including routed models.
                loomc_module_t *roundtrip = nullptr;
                ASSERT_TRUE(LinkConfiguredProducts(context, workspace, "",
                                                   {path.string()}, roots, true,
                                                   &roundtrip, &error))
                    << error;
                loomc_source_t *selected = nullptr;
                ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
                    roundtrip, nullptr, loomc_allocator_system(), &selected)));
                const auto bytes = loomc_source_contents(selected);
                source.assign(reinterpret_cast<const char *>(bytes.data),
                              bytes.data_length);
                loomc_source_release(selected);
                loomc_module_release(roundtrip);
              }
              for (const char *expert : {"ffn_gate_inp", "ffn_gate_up_exps",
                                         "ffn_down_exps", "pre_ffw_norm_2"}) {
                if (profile == -1)
                  EXPECT_NE(source.find(expert), std::string::npos) << expert;
                else
                  EXPECT_EQ(source.find(expert), std::string::npos) << expert;
              }
              if (profile == -1) {
                for (const char *kernel :
                     {"llm.experts.group_counts_g64_x128_t8_large",
                      "llm.platform.experts.grouped_half.q4_geglu_large",
                      "llm.platform.experts.grouped_half.q5_down_large",
                      "llm.platform.experts.grouped_half.q8_down_large"}) {
                  const auto launch = source.find(
                      std::string("kernel.launch @") + kernel + "[");
                  if (rows >= 64)
                    EXPECT_NE(launch, std::string::npos) << kernel;
                  else
                    EXPECT_EQ(launch, std::string::npos) << kernel;
                }
                for (const char *kernel :
                     {"gemma4_expert_geglu", "gemma4_expert_down_q5_0",
                      "gemma4_expert_down_q8_0"})
                  EXPECT_EQ(source.find(std::string("kernel.launch @") +
                                        kernel + "["),
                            std::string::npos)
                      << kernel;
              }
              // Each admitted actual profile exposes local and global attention
              // roots (including shared-cache read roles for layer-input
              // models). Runtime singleton admission is shared across C1 and
              // larger C.
              for (const char *kernel :
                   {"llm.platform.attention.decode_wide_h256_state",
                    "llm.platform.attention.decode_wide_h512_state",
                    "llm.platform.attention.combine_decode_wide_state"})
                EXPECT_NE(
                    source.find(std::string("kernel.launch @") + kernel + "["),
                    std::string::npos)
                    << "profile=" << profile << ", rows=" << rows << ", "
                    << kernel;
              if (rows > 1)
                EXPECT_NE(source.find("kernel.launch @llm.attention."
                                      "publish_wide_singleton["),
                          std::string::npos)
                    << "profile=" << profile << ", rows=" << rows;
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
