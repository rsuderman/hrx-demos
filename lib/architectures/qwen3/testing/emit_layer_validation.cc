// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Actual GGUF facts plus maintained wrappers; arithmetic/state oracles live in
// the existing kernel tests. Old-versus-new parity is external migration
// evidence.
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "tools/model/model_descriptor.h"
#include <fstream>
#include <charconv>
#include <cmath>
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
  if (argc != 4 && argc != 5 && argc != 6) {
    std::fprintf(
        stderr,
        "usage: emitter LIBRARY_ROOT GGUF OUTPUT_DIRECTORY [--context CAPACITY]\n");
    return 1;
  }
  std::filesystem::create_directories(argv[3]);
  std::unique_ptr<FILE, decltype(&std::fclose)> input(std::fopen(argv[2], "rb"),
                                                      std::fclose);
  if (!input || std::setvbuf(input.get(), nullptr, _IONBF, 0))
    return 1;
  model::ModelDescriptor descriptor;
  std::string error;
  model::GgufCatalog catalog;
  if (!model::ReadGgufCatalog(input.get(), &catalog, &error) ||
      !model::LoadModelDescriptor(catalog, &descriptor, &error) ||
      (descriptor.family != "qwen3" && descriptor.family != "phi3" &&
       descriptor.family != "mellum" && descriptor.family != "laguna" &&
       descriptor.family != "muse-glimmer" && descriptor.family != "qwen3vl" &&
       descriptor.family != "minicpm3" && descriptor.family != "smollm3")) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  const bool minicpm = descriptor.family == "minicpm3";
  const bool smol = descriptor.family == "smollm3";
  uint64_t smol_layer = 0;
  if (smol) {
    if (argc != 5)
      return 1;
    const std::string value(argv[4]);
    const auto parsed =
        std::from_chars(value.data(), value.data() + value.size(), smol_layer);
    if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size() ||
        (smol_layer != 2 && smol_layer != 3))
      return 1;
  }
  const bool muse = descriptor.family == "muse-glimmer";
  const bool mellum = descriptor.family == "mellum";
  const bool laguna = descriptor.family == "laguna";
  uint64_t context_capacity = muse ? 2112 : laguna ? 640 : mellum ? 1152 : 128;
  if (argc == 6) {
    if (descriptor.family != "phi3" || std::string(argv[4]) != "--context")
      return 1;
    const std::string value(argv[5]);
    const auto parsed = std::from_chars(
        value.data(), value.data() + value.size(), context_capacity);
    if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size())
      return 1;
  }
  // Long-context numerical witnesses exercise the actual first layer with a
  // one-layer KV allocation. The ordinary epoch emitter separately materializes
  // all original layers, so this does not claim a smaller production model.
  if (argc == 6)
    descriptor.layers.resize(1);
  ConfigurationFacts config;
  if (!DeriveConfiguration(descriptor, argv[2], {17, context_capacity}, &config,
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
  const bool phi = descriptor.family == "phi3";
  std::vector<const char *> roots = {
      "validated.qwen3.layer0", "validated.qwen3.ffn0",
      "validated.qwen3.attention0", "validated.qwen3.qkv0"};
  if (phi)
    roots = {"validated.phi3.layer0", "validated.phi3.ffn0",
             "validated.phi3.attention0"};
  if (mellum)
    roots = {"validated.mellum.layer0",     "validated.mellum.ffn0",
             "validated.mellum.attention0", "validated.mellum.layer1",
             "validated.mellum.ffn1",       "validated.mellum.attention1",
             "validated.mellum.layer3",     "validated.mellum.ffn3",
             "validated.mellum.attention3", "validated.mellum.layer6",
             "validated.mellum.ffn6",       "validated.mellum.attention6",
             "validated.mellum.layer7",     "validated.mellum.ffn7",
             "validated.mellum.attention7", "validated.mellum.layer27",
             "validated.mellum.ffn27",      "validated.mellum.attention27",
             "validated.mellum.window0",    "validated.mellum.window3"};
  if (laguna)
    roots = {"validated.laguna.layer0",     "validated.laguna.ffn0",
             "validated.laguna.attention0", "validated.laguna.layer1",
             "validated.laguna.ffn1",       "validated.laguna.attention1",
             "validated.laguna.layer4",     "validated.laguna.ffn4",
             "validated.laguna.attention4", "validated.laguna.qk8",
             "validated.laguna.qk48",       "validated.laguna.window0",
             "validated.laguna.window1"};
  if (muse)
    roots = {"validated.muse-glimmer.layer2",
             "validated.muse-glimmer.attention2",
             "validated.muse-glimmer.ffn2",
             "validated.muse-glimmer.layer3",
             "validated.muse-glimmer.attention3",
             "validated.muse-glimmer.ffn3",
             "validated.muse-glimmer.layer4",
             "validated.muse-glimmer.attention4",
             "validated.muse-glimmer.ffn4"};
  if (minicpm)
    roots = {"validated.minicpm3.layer0",     "validated.minicpm3.attention0",
             "validated.minicpm3.ffn0",       "validated.minicpm3.layer7",
             "validated.minicpm3.attention7", "validated.minicpm3.ffn7",
             "validated.minicpm3.layer61",    "validated.minicpm3.attention61",
             "validated.minicpm3.ffn61"};
  const bool seams = argc == 5 && minicpm && std::string(argv[4]) == "--seams";
  if (argc == 5 && !smol) {
    if (seams)
      roots = {"validated.minicpm3.seams0"};
    else {
      if ((!muse && !minicpm) || std::string(argv[4]) != "--stages")
        return 1;
      roots =
          minicpm
              ? std::vector<const char *>{"validated.minicpm3.embedding",
                                          "validated.minicpm3.head"}
              : std::vector<const char *>{"validated.muse-glimmer.embedding",
                                          "validated.muse-glimmer.head"};
    }
  }
  std::vector<std::string> smol_roots;
  if (smol) {
    const auto prefix = std::string("validated.smollm3.");
    for (const auto *stage : {"layer", "ffn", "attention"})
      smol_roots.push_back(prefix + stage + std::to_string(smol_layer));
    for (const int layer : {4, 30, 31, 32})
      smol_roots.push_back(prefix + "attention" + std::to_string(layer));
    roots.clear();
    for (const auto &root : smol_roots)
      roots.push_back(root.c_str());
  }
  const auto library = std::filesystem::path(argv[1]);
  const std::string numeric_family =
      descriptor.family == "qwen3vl" ? "qwen3" : descriptor.family;
  auto product =
      (library / ("lib/architectures/" + numeric_family +
                  (seams                  ? "/seam_fixture.loombc"
                   : minicpm && argc == 5 ? "/stage_fixture.loombc"
                                          : "/layer_fixture.loombc")))
          .string();
  loomc_module_t *module = nullptr;
  if (!LinkConfiguredProducts(
          context, workspace, config.source,
          {product,
           (library /
            "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc")
               .string(),
           (library /
            "lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc")
               .string(),
           (library / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
           (library /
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
  const uint64_t layers = descriptor.layers.size(),
                 pool = (context_capacity + 63) / 64 * 64, base = 768 + 4 * 129;
  const auto hidden = descriptor.embedding_width,
             head = minicpm ? 128 : descriptor.key_head_width;
  const auto qheads = descriptor.layers.front().query_heads,
             kvheads = descriptor.layers.front().kv_heads;
  const auto kv = kvheads * head;
  std::ofstream layout(std::string(argv[3]) + "/layout.json");
  layout << "{\"family\":\"" << descriptor.family
         << "\",\"context\":" << context_capacity
         << ",\"rows\":17,\"layers\":" << layers << ",\"pool\":" << pool
         << ",\"cache_base\":" << base
         << ",\"map_origin\":2048,\"cache_bytes\":"
         << base + 4 * layers * pool * kv
         << ",\"map_bytes\":" << 2048 + 4 * (pool / 64)
         << ",\"hidden\":" << hidden << ",\"head\":" << head
         << ",\"query_heads\":" << qheads << ",\"kv_heads\":" << kvheads
         << ",\"ffn\":" << descriptor.layers.front().feed_forward_width
         << ",\"epsilon\":" << std::setprecision(17) << descriptor.rms_epsilon
         << ",\"rope_log_step\":"
         << float(-2 * std::log(descriptor.rope.base) / descriptor.rope.width)
         << ",\"rope_kind\":\"" << descriptor.rope.scaling_kind << "\""
         << ",\"rope_factor\":" << descriptor.rope.scaling_factor
         << ",\"rope_low\":" << descriptor.rope.yarn_low
         << ",\"rope_high\":" << descriptor.rope.yarn_high
         << ",\"rope_amplitude\":"
         << (phi ? descriptor.rope.longrope_amplitude
                 : descriptor.rope.yarn_amplitude)
         << ",\"attention_scale\":"
         << (minicpm ? 1.0f / std::sqrt(96.0f)
                     : float(1 / std::sqrt(double(head))))
         << ",\"windows\":[";
  for (size_t i = 0; i < descriptor.layers.size(); ++i) {
    if (i)
      layout << ",";
    layout << descriptor.layers[i].attention_window;
  }
  layout << "],\"layer_query_heads\":[";
  for (size_t i = 0; i < descriptor.layers.size(); ++i) {
    if (i)
      layout << ",";
    layout << descriptor.layers[i].query_heads;
  }
  layout << "],\"tensors\":[";
  bool first = true;
  for (const auto &tensor : catalog.tensors) {
    if (smol &&
        tensor.name.rfind("blk." + std::to_string(smol_layer) + ".", 0) != 0)
      continue;
    if (!smol && !minicpm && !mellum && !laguna && !muse &&
        tensor.name.rfind("blk.0.", 0) != 0 &&
        tensor.name !=
            (phi && context_capacity > descriptor.rope.original_context
                 ? "rope_factors_long.weight"
                 : "rope_factors_short.weight"))
      continue;
    if (!first)
      layout << ",";
    first = false;
    layout << "{\"name\":\"" << tensor.name
           << "\",\"tag\":" << tensor.storage_type
           << ",\"offset\":" << tensor.absolute_offset
           << ",\"bytes\":" << tensor.byte_size
           << ",\"input\":" << tensor.normalized_extents[0]
           << ",\"output\":" << tensor.normalized_extents[1] << "}";
  }
  layout << "]";
  if (smol)
    layout << ",\"layer\":" << smol_layer;
  layout << "}\n";
  ok = bool(layout) && ok;
  if (laguna) {
    loomc_module_t *routing = nullptr;
    const auto route_product =
        (library / "lib/architectures/laguna/routing_fixture.loombc").string();
    if (!LinkConfiguredProducts(
            context, workspace, config.source,
            {route_product,
             (library / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
             (library /
              "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
                 .string()},
            {"validated.laguna.route1", "validated.laguna.route4"}, true,
            &routing, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    for (auto format :
         {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
      loomc_module_serialize_options_t serialize{};
      serialize.format = format;
      auto path = std::string(argv[3]) + "/configured_routes" +
                  (format == LOOMC_SOURCE_FORMAT_TEXT ? ".loom" : ".loombc");
      ok = Ok(loomc_module_serialize_to_path(
               routing, &serialize, loomc_make_cstring_view(path.c_str()),
               loomc_allocator_system())) &&
           ok;
    }
    loomc_module_release(routing);
  }
  loomc_module_release(module);
  loomc_workspace_release(workspace);
  loomc_context_release(context);
  loomc_target_environment_release(env);
  return ok ? 0 : 1;
}
