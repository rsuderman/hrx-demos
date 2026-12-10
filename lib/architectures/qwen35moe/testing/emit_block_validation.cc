// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Actual GGUF facts plus maintained wrappers; arithmetic/state oracles live in
// the existing kernel tests. Old-versus-new parity is external migration
// evidence.
#include "lib/loomify/gguf_model_builder.h"
#include "lib/loomify/linking.h"
#include "tools/model/model_descriptor.h"
#include <fstream>
#include "loomc/target/amdgpu.h"
#include <cstdio>
#include <filesystem>
#include <memory>
using namespace hrx;
using namespace hrx::loomify_gguf;
namespace {
bool Ok(loomc_status_t status) {
  bool ok = loomc_status_is_ok(status);
  if (!ok) {
    auto m = loomc_status_message(status);
    std::fprintf(stderr, "%.*s\n", int(m.size), m.data);
  }
  loomc_status_free(status);
  return ok;
}
} // namespace
int main(int argc, char **argv) {
  if (argc < 4)
    return 1;
  std::filesystem::create_directories(argv[3]);
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  std::vector<std::string> members{argv[2]};
  bool attention_only = false;
  for (int i = 4; i < argc; ++i) {
    if (std::string(argv[i]) == "--attention-only")
      attention_only = true;
    else
      members.emplace_back(argv[i]);
  }
  if (!(members.size() == 1
            ? GgufModelBuilder::Open(members.front(), &builder, &error)
            : GgufModelBuilder::OpenSplit(members, &builder, &error)) ||
      (builder->descriptor().family != "qwen35moe" &&
       !(attention_only && builder->descriptor().family == "qwen35"))) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  const auto &descriptor = builder->descriptor();
  GgufBuildOptions build;
  build.library_root = argv[1];
  build.prefill_capacity = 3;
  build.context_capacity = attention_only ? 128 : 64;
  std::unique_ptr<GgufConfiguration> config;
  if (!builder->ConfigureNumerical(build, &config, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  loomc_target_environment_t *env = nullptr;
  loomc_context_t *context = nullptr;
  loomc_workspace_t *workspace = nullptr;
  if (!Ok(loomc_target_environment_create_amdgpu(loomc_allocator_system(),
                                                 &env)))
    return 1;
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = env;
  loomc_context_options_t options{};
  options.next = &target;
  if (!Ok(loomc_context_create(&options, loomc_allocator_system(), &context)) ||
      !Ok(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                 &workspace)))
    return 1;
  std::vector<const char *> roots = {
      "validated.qwen.gdn1",        "validated.qwen.gdn1_t3",
      "validated.qwen.gdn2",        "validated.qwen.gdn2_t3",
      "validated.qwen.gdn0",        "validated.qwen.gdn0_t3",
      "validated.qwen.gdn4",        "validated.qwen.gdn4_t3",
      "validated.qwen.attention3",  "validated.qwen.attention3_t3",
      "validated.qwen.attention19", "validated.qwen.attention19_t3"};
  if (attention_only)
    roots = {"validated.qwen.attention3", "validated.qwen.attention3_t3",
             "validated.qwen.attention19", "validated.qwen.attention19_t3"};
  auto product =
      (std::filesystem::path(argv[1]) /
       (attention_only
            ? "lib/architectures/qwen35moe/attention_only_fixture.loombc"
            : "lib/architectures/qwen35moe/block_fixture.loombc"))
          .string();
  loomc_module_t *module = nullptr;
  if (!LinkConfiguredProducts(
          context, workspace, config->configuration_source(),
          {product,
           (std::filesystem::path(argv[1]) /
            "lib/platforms/amdgpu/gfx11/targets.loombc")
               .string(),
           (std::filesystem::path(argv[1]) /
            "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc")
               .string(),
           (std::filesystem::path(argv[1]) /
            "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
               .string(),
           (std::filesystem::path(argv[1]) /
            "lib/platforms/amdgpu/gfx11/attention_h256_implementation.loombc")
               .string()},
          roots, true, &module, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  bool ok = true;
  for (auto format : {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
    loomc_module_serialize_options_t serialize{};
    serialize.format = format;
    auto path = std::string(argv[3]) + "/configured_blocks" +
                (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc");
    ok = Ok(loomc_module_serialize_to_path(
             module, &serialize, loomc_make_cstring_view(path.c_str()),
             loomc_allocator_system())) &&
         ok;
  }
  // Test allocation geometry from the admitted descriptor. No alternate
  // production configuration or model sequence is emitted by this fixture.
  if (!descriptor.ssm)
    return 1;
  const uint64_t history = 4 * descriptor.ssm->convolution_history_elements;
  const uint64_t recurrent = 4 * descriptor.ssm->recurrent_state_elements;
  const uint64_t plane =
      2 * descriptor.layers.at(3).kv_heads * descriptor.key_head_width;
  const uint64_t attention_width =
      descriptor.layers.at(3).query_heads * descriptor.key_head_width;
  std::ofstream layout(std::string(argv[3]) + "/layout.json");
  layout << "{\"attention_only\":" << (attention_only ? "true" : "false")
         << ",\"hidden\":" << descriptor.embedding_width
         << ",\"inner_width\":" << descriptor.ssm->inner_width
         << ",\"query_width\":" << attention_width
         << ",\"head_size\":" << descriptor.key_head_width
         << ",\"query_heads\":" << descriptor.layers.at(3).query_heads
         << ",\"kv_heads\":" << descriptor.layers.at(3).kv_heads
         << ",\"residual_bytes\":" << 512 * descriptor.embedding_width * 4
         << ",\"gdn_history_bytes\":" << history
         << ",\"gdn_recurrent_bytes\":" << recurrent
         << ",\"gdn_state_bytes\":" << history + recurrent
         << ",\"plane_token_bytes\":" << plane
         << ",\"pool\":" << build.context_capacity
         << ",\"map_origin\":2048,\"state_origin\":256,\"capture_bytes\":"
         << 512 * std::max(attention_width, descriptor.ssm->inner_width) * 4;

  layout << ",\"bindings\":{";
  for (uint32_t layer : std::vector<uint32_t>{0u, 1u, 2u, 3u, 4u, 19u}) {
    if (layer)
      layout << ",";
    layout << "\"" << layer << "\":[";
    bool first = true;
    for (const auto &binding : descriptor.layers.at(layer).tensors) {
      if (!first)
        layout << ",";
      first = false;
      layout << "\"" << binding.tensor.name << "\"";
    }
    layout << "]";
  }
  layout << "}}\n";
  ok = bool(layout) && ok;
  loomc_module_release(module);
  loomc_workspace_release(workspace);
  loomc_context_release(context);
  loomc_target_environment_release(env);
  return ok ? 0 : 1;
}
