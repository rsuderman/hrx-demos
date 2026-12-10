// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Actual configuration and production FFN, using the existing parameter
// reflector.
#include "lib/loomify/configuration.h"
#include "lib/loomify/gguf_model_builder.h"
#include "lib/loomify/linking.h"
#include "loomc/target/amdgpu.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
using namespace hrx;
using namespace hrx::loomify_gguf;
namespace {
bool Ok(loomc_status_t status) {
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    const auto message = loomc_status_message(status);
    std::fprintf(stderr, "%.*s\n", int(message.size), message.data);
  }
  loomc_status_free(status);
  return ok;
}
} // namespace
int main(int argc, char **argv) {
  if (argc != 5)
    return 1;
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  if (!GgufModelBuilder::Open(argv[2], &builder, &error))
    return 1;
  const auto &descriptor = builder->descriptor();
  const auto C = std::stoull(argv[4]);
  if (descriptor.family != "gemma3" || (C != 1 && C != 17))
    return 1;
  ConfigurationFacts config;
  if (!DeriveConfiguration(descriptor, argv[2], {C, 128}, &config, &error))
    return 1;
  // Five-buffer ABI reuses the Gemma layer harness; map/cache remain untouched.
  std::ostringstream wrapper;
  wrapper
      << "command.decl @loomify.gemma3.ffn(%layer:index,%phase:index,%C:index) launch(%p:buffer,%r:buffer,%c:buffer)\n"
      << "kernel.decl @llm.epoch.snapshot_count() launch(%kind:index,%origin:offset,%epoch:buffer,%count:buffer)\n"
      << "command.def public @validated.gemma3.ffn0() launch(%p:buffer,%r:buffer,%e:buffer,%m:buffer,%k:buffer) {\n"
      << " %C=index.constant " << C << " : index\n"
      << " %zero=index.constant 0 : index\n %origin=index.constant 12 : offset\n"
      << " %bytes=index.constant 12 : offset\n %count=buffer.alloca<global> align(256) %bytes : buffer\n"
      << " kernel.launch @llm.epoch.snapshot_count(%zero,%origin,%e,%count) : (index,offset,buffer,buffer)\n"
      << " command.launch @loomify.gemma3.ffn[%zero,%zero,%C](%p,%r,%count) : [index,index,index](buffer,buffer,buffer)\n command.return\n}\n";
  config.source += wrapper.str();
  loomc_target_environment_t *environment = nullptr;
  if (!Ok(loomc_target_environment_create_amdgpu(loomc_allocator_system(),
                                                 &environment)))
    return 1;
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *context = nullptr;
  loomc_workspace_t *workspace = nullptr;
  if (!Ok(loomc_context_create(&options, loomc_allocator_system(), &context)) ||
      !Ok(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                 &workspace)))
    return 1;
  loomc_module_t *module = nullptr;
  const auto library = std::filesystem::path(argv[1]);
  if (!LinkConfiguredProducts(
          context, workspace, config.source,
          {(library / "lib/architectures/gemma3/implementation.loombc")
               .string(),
           (library / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
           (library /
            "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
               .string()},
          {"validated.gemma3.ffn0"}, true, &module, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::filesystem::create_directories(argv[3]);
  bool ok = true;
  for (const auto format :
       {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
    loomc_module_serialize_options_t serialization{};
    serialization.format = format;
    const auto path =
        std::string(argv[3]) + "/configured_layer" +
        (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc");
    ok = Ok(loomc_module_serialize_to_path(
             module, &serialization, loomc_make_cstring_view(path.c_str()),
             loomc_allocator_system())) &&
         ok;
  }
  std::ofstream(std::string(argv[3]) + "/configuration.loom") << config.source;
  std::ofstream layout(std::string(argv[3]) + "/layout.json");
  layout
      << "{\"family\":\"gemma3\",\"ffn_only\":true,\"rows\":" << C
      << ",\"pool\":128,\"hidden\":" << descriptor.embedding_width
      << ",\"kv\":0,\"cache_base\":0,\"cache_bytes\":0,\"map_bytes\":0,\"epsilon\":"
      << std::setprecision(17) << descriptor.rms_epsilon << "}\n";
  ok = bool(layout) && ok;
  loomc_module_release(module);
  loomc_workspace_release(workspace);
  loomc_context_release(context);
  loomc_target_environment_release(environment);
  return ok ? 0 : 1;
}
