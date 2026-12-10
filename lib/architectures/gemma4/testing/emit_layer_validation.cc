// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Actual GGUF facts plus maintained wrappers; arithmetic/state oracles live in
// the existing kernel tests. Old-versus-new parity is external migration
// evidence.
#include "lib/loomify/configuration.h"
#include "lib/loomify/gguf_model_builder.h"
#include "lib/loomify/linking.h"
#include "tools/model/model_descriptor.h"
#include <fstream>
#include <set>
#include <sstream>
#include <iomanip>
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
  if (argc != 5 && argc != 6) {
    std::fprintf(
        stderr, "usage: emitter LIBRARY_ROOT GGUF OUTPUT_DIRECTORY CAPACITY\n");
    return 1;
  }
  std::filesystem::create_directories(argv[3]);
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  if (!GgufModelBuilder::Open(argv[2], &builder, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  const auto &descriptor = builder->descriptor();
  const bool inputs =
      argc == 6 && std::string(argv[5]) == "layer_input_components";
  const uint64_t capacity = inputs ? 1088 : 128;
  ConfigurationFacts config;
  const uint64_t C = std::stoull(argv[4]);
  if (!DeriveConfiguration(descriptor, argv[2], {C, capacity}, &config,
                           &error)) {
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
      "validated.gemma4.layer0",      "validated.gemma4.ffn0",
      "validated.gemma4.attention0",  "validated.gemma4.layer3",
      "validated.gemma4.ffn3",        "validated.gemma4.attention3",
      "validated.gemma4.layer5",      "validated.gemma4.ffn5",
      "validated.gemma4.attention5",  "validated.gemma4.layer6",
      "validated.gemma4.ffn6",        "validated.gemma4.attention6",
      "validated.gemma4.layer7",      "validated.gemma4.ffn7",
      "validated.gemma4.attention7",  "validated.gemma4.layer8",
      "validated.gemma4.ffn8",        "validated.gemma4.attention8",
      "validated.gemma4.layer29",     "validated.gemma4.ffn29",
      "validated.gemma4.attention29", "validated.gemma4.seams0",
      "validated.gemma4.seams3",      "validated.gemma4.seams5",
      "validated.gemma4.seams6",      "validated.gemma4.seams8"};
  if (argc == 6) {
    if (inputs) {
      roots = {
          "validated.gemma4.ple_prepare",     "validated.gemma4.ple_inject0",
          "validated.gemma4.ple_last",        "validated.gemma4.local_producer",
          "validated.gemma4.global_producer", "validated.gemma4.local_consumer",
          "validated.gemma4.global_consumer"};
      const auto producers =
          descriptor.layers.size() - descriptor.shared_kv_layers;
      if (!descriptor.layer_input_width || producers < 2)
        return 1;
      std::ostringstream wrappers;
      wrappers
          << "command.decl @loomify.gemma4.attention(%layer:index,%C:index,%origin:offset) launch(%parameters:buffer,%normal:buffer,%count:buffer,%epoch:buffer,%map:buffer,%cache:buffer,%output:buffer)\n";
      const auto add_attention = [&](const char *name, uint64_t layer) {
        wrappers
            << "command.def public @validated.gemma4." << name
            << "() launch(%parameters:buffer,%normal:buffer,%count:buffer,%epoch:buffer,%map:buffer,%cache:buffer,%output:buffer) {\n"
            << " %C = config.get @loomify.serving.token_capacity : index\n"
            << " %layer = index.constant " << layer << " : index\n"
            << " %origin = index.constant 12 : offset\n"
            << " command.launch @loomify.gemma4.attention[%layer,%C,%origin](%parameters,%normal,%count,%epoch,%map,%cache,%output) : [index,index,offset](buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n command.return\n}\n";
      };
      add_attention("local_producer", producers - 2);
      add_attention("global_producer", producers - 1);
      add_attention("local_consumer", producers);
      const auto global_consumer = [&]() {
        for (size_t i = producers; i < descriptor.layers.size(); ++i)
          if (!descriptor.layers[i].attention_window)
            return i;
        return descriptor.layers.size();
      }();
      if (global_consumer == descriptor.layers.size())
        return 1;
      add_attention("global_consumer", global_consumer);
      config.source += wrappers.str();
    } else if (std::string(argv[5]) == "bolt_components") {
      roots = {"validated.gemma4.ple_prepare", "validated.gemma4.ple_inject0",
               "validated.gemma4.ple_inject41", "validated.gemma4.consumer24",
               "validated.gemma4.consumer29"};
    } else if (std::string(argv[5]) == "validated.gemma4.projection_replay3") {
      roots = {"validated.gemma4.projection_replay3"};
    } else {
      return 1;
    }
  }
  auto product = (std::filesystem::path(argv[1]) /
                  "lib/architectures/gemma4/layer_fixture.loombc")
                     .string();
  loomc_module_t *module = nullptr;
  if (!LinkConfiguredProducts(
          context, workspace, config.source,
          {product,
           (std::filesystem::path(argv[1]) /
            "lib/platforms/amdgpu/gfx11/targets.loombc")
               .string(),
           (std::filesystem::path(argv[1]) /
            "lib/platforms/amdgpu/gfx11/attention_h512_implementation.loombc")
               .string(),
           (std::filesystem::path(argv[1]) /
            "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
               .string()},
          roots, true, &module, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  bool ok = true;
  for (auto format : {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
    loomc_module_serialize_options_t serialize{};
    serialize.format = format;
    auto path = std::string(argv[3]) + "/configured_layer" +
                (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc");
    ok = Ok(loomc_module_serialize_to_path(
             module, &serialize, loomc_make_cstring_view(path.c_str()),
             loomc_allocator_system())) &&
         ok;
  }
  std::ofstream(std::string(argv[3]) + "/configuration.loom") << config.source;
  const auto fact = [&](const char *name) {
    const std::string prefix = std::string("config.def @") + name + " = ";
    auto pos = config.source.find(prefix);
    if (pos == std::string::npos)
      std::abort();
    return std::stoull(config.source.substr(pos + prefix.size()));
  };
  std::ofstream layout(std::string(argv[3]) + "/layout.json");
  layout << "{\"rows\":" << C << ",\"layers\":" << descriptor.layers.size()
         << ",\"pool\":" << capacity
         << ",\"hidden\":" << descriptor.embedding_width
         << ",\"kv\":" << fact("gemma4.model.padded_kv_width")
         << ",\"cache_base\":" << fact("loomify.serving.cache_base")
         << ",\"map_origin\":" << fact("loomify.attention.map_origin")
         << ",\"cache_bytes\":" << fact("gemma4.model.cache_bytes")
         << ",\"map_bytes\":" << 2048 + 4 * ((capacity + 63) / 64)
         << ",\"layer_input_width\":" << descriptor.layer_input_width
         << ",\"shared_kv_layers\":" << descriptor.shared_kv_layers
         << ",\"epsilon\":" << std::setprecision(17) << descriptor.rms_epsilon
         << ",\"tensors\":[";
  std::set<std::string> names;
  bool first = true;
  for (const auto &p : config.parameters) {
    if (!names.insert(p.tensor.name).second)
      continue;
    if (!first)
      layout << ",";
    first = false;
    layout << "{\"name\":\"" << p.tensor.name
           << "\",\"offset\":" << p.tensor.absolute_offset
           << ",\"bytes\":" << p.tensor.byte_size
           << ",\"tag\":" << p.tensor.storage_type
           << ",\"rank\":" << p.tensor.rank
           << ",\"input\":" << p.tensor.normalized_extents[0]
           << ",\"output\":" << p.tensor.normalized_extents[1] << "}";
  }
  layout << "]}\n";
  ok = bool(layout) && ok;
  loomc_module_release(module);
  loomc_workspace_release(workspace);
  loomc_context_release(context);
  loomc_target_environment_release(env);
  return ok ? 0 : 1;
}
