// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/linking.h"
#include "loomc/context.h"
#include "loomc/module.h"
#include "loomc/status.h"
#include "loomc/target/amdgpu.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Runfile(const std::string &path) {
  return std::string(std::getenv("TEST_SRCDIR")) + "/" +
         std::getenv("TEST_WORKSPACE") + "/" + path;
}
long long RowBytes(int tag, int width) {
  switch (tag) {
  case 12:
    return width / 256 * 144;
  case 13:
    return width / 256 * 176;
  case 14:
    return width / 256 * 210;
  case 8:
    return width / 32 * 34;
  case 6:
    return width / 32 * 22;
  case 39:
    return width / 32 * 17;
  default:
    return width;
  }
}
TEST(GroupedGenericExperts, IndependentPhysicalRoleAndGeometryContracts) {
  loomc_target_environment_t *raw_env = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(loomc_target_environment_create_amdgpu(
      loomc_allocator_system(), &raw_env)));
  Owner<loomc_target_environment_t, loomc_target_environment_release> env(
      raw_env, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = env.get();
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *raw_context = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(
      loomc_context_create(&options, loomc_allocator_system(), &raw_context)));
  Owner<loomc_context_t, loomc_context_release> context(raw_context,
                                                        loomc_context_release);
  loomc_workspace_t *raw_workspace = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(loomc_workspace_create(
      nullptr, loomc_allocator_system(), &raw_workspace)));
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      raw_workspace, loomc_workspace_release);

  for (const bool bc : {false, true}) {
    for (const std::string kind :
         {"valid_mixed",    "valid_x256_t6",   "valid_max",
          "valid_max_q8",   "valid_block32",   "valid_f704",
          "valid_qwen3moe", "valid_qwen35moe", "valid_qwen35moe_large",
          "valid_lfm2moe",  "valid_mellum",    "valid_laguna",
          "valid_flint",    "valid_x60",       "capacity0",
          "capacity513",    "experts257",      "fanout5",
          "fanout0",        "width_small",     "hidden_large",
          "unaligned",      "gate_block",      "down_block",
          "gate_short",     "up_long",         "down_short",
          "unsupported",    "nvfp4",           "count_short",
          "ids_type",       "input_short",     "output_short"}) {
      SCOPED_TRACE(kind + (bc ? "/BC" : "/SOURCE"));
      int C = kind == "capacity0"               ? 0
              : kind == "capacity513"           ? 513
              : kind.rfind("valid_max", 0) == 0 ? 512
                                                : 1;
      int D = kind.rfind("valid_max", 0) == 0                   ? 3072
              : kind == "width_small"                           ? 448
              : kind == "unaligned"                             ? 513
              : kind == "gate_block" || kind == "valid_block32" ? 576
                                                                : 512;
      int F = kind.rfind("valid_max", 0) == 0                ? 3072
              : kind == "hidden_large"                       ? 3136
              : kind == "valid_f704" || kind == "down_block" ? 704
                                                             : 512;
      int X = kind.rfind("valid_max", 0) == 0 || kind == "valid_x256_t6" ? 256
              : kind == "experts257"                                     ? 257
                                                                         : 32;
      int T = kind == "fanout5"                 ? 5
              : kind == "fanout0"               ? 0
              : kind.rfind("valid_max", 0) == 0 ? 8
                                                : 6;
      int gt = kind == "valid_block32" ? 8
               : kind == "unsupported" ? 255
               : kind == "nvfp4"       ? 40
                                       : 12;
      int ut = kind == "valid_block32" ? 6 : 13;
      int dt = kind == "valid_f704" || kind == "valid_block32" ? 39 : 14;
      if (kind == "valid_max_q8") {
        gt = 8;
        ut = 8;
        dt = 8;
      }
      if (kind == "valid_x60") {
        C = 512;
        D = 2048;
        F = 1408;
        X = 60;
        T = 4;
        gt = ut = 12;
        dt = 6;
      }
      // Maintained model catalog geometries, without changing their caller
      // selection. Mellum deliberately exercises independent Q5_K up storage.
      if (kind == "valid_qwen3moe") {
        C = 17;
        D = 2048;
        F = 768;
        X = 128;
        T = 8;
        gt = 12;
        ut = 12;
        dt = 14;
      }
      if (kind == "valid_qwen35moe" || kind == "valid_laguna") {
        C = 17;
        D = 2048;
        F = 512;
        X = 256;
        T = 8;
        gt = 12;
        ut = 12;
        dt = 12;
      }
      if (kind == "valid_qwen35moe_large") {
        C = 17;
        D = 3072;
        F = 1024;
        X = 256;
        T = 8;
        gt = 12;
        ut = 12;
        dt = 12;
      }
      if (kind == "valid_lfm2moe") {
        C = 17;
        D = 2048;
        F = 1536;
        X = 64;
        T = 4;
        gt = 12;
        ut = 12;
        dt = 14;
      }
      if (kind == "valid_mellum") {
        C = 17;
        D = 2304;
        F = 896;
        X = 64;
        T = 8;
        gt = 12;
        ut = 13;
        dt = 6;
      }
      if (kind == "valid_flint") {
        C = 17;
        D = 2048;
        F = 512;
        X = 256;
        T = 6;
        gt = 8;
        ut = 8;
        dt = 8;
      }
      long long GB = X * F * RowBytes(gt, D) - (kind == "gate_short");
      long long UB = X * F * RowBytes(ut, D) + (kind == "up_long");
      long long DB = X * D * RowBytes(dt, F) - (kind == "down_short");
      std::vector<std::pair<std::string, std::string>> views = {
          {"count", kind == "count_short" ? "2xi32" : "3xi32"},
          {"ids", std::to_string(C) + "x" + std::to_string(T) +
                      (kind == "ids_type" ? "xf32" : "xi32")},
          {"input", std::to_string(C) + "x" +
                        std::to_string(D - (kind == "input_short")) + "xf32"},
          {"gate", std::to_string(GB) + "xi8"},
          {"up", std::to_string(UB) + "xi8"},
          {"down", std::to_string(DB) + "xi8"},
          {"output", std::to_string(C) + "x" + std::to_string(T) + "x" +
                         std::to_string(D - (kind == "output_short")) +
                         "xf32"}};
      std::ostringstream source, call, types;
      std::string parameters;
      for (const auto &[name, shape] : views) {
        if (!parameters.empty())
          parameters += ",";
        parameters += "%" + name + ":buffer";
      }
      source
          << R"(template.decl @llm.ffn.grouped_generic.swiglu(%C:index,%D:index,%F:index,%X:index,%T:index,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%count:view<3xi32>,%ids:view<[%C]x[%T]xi32>,%input:view<[%C]x[%D]xf32>,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%output:view<[%C]x[%T]x[%D]xf32>)
command.def public @probe() launch() {
  %origin=index.constant 64:offset
)";
      const std::vector<std::pair<std::string, long long>> constants = {
          {"C", C},   {"D", D},   {"F", F},   {"X", X},   {"T", T},  {"gt", gt},
          {"ut", ut}, {"dt", dt}, {"GB", GB}, {"UB", UB}, {"DB", DB}};
      for (const auto &[name, value] : constants) {
        source << "  %" << name << "=index.constant " << value << ":index\n";
        if (call.tellp() > 0) {
          call << ",";
          types << ",";
        }
        call << "%" << name;
        types << "index";
      }
      for (const auto &[name, shape] : views) {
        source << "  %" << name << "v=buffer.view %" << name
               << "[%origin]:buffer -> view<" << shape << ">\n";
        call << ",%" << name << "v";
        types << ",view<" << shape << ">";
      }
      source << "  template.apply<@llm.ffn.grouped_generic.swiglu>("
             << call.str() << "):(" << types.str()
             << ")\n  command.return\n}\n";
      std::string text = source.str();
      const auto launch = text.find("launch() {");
      text.replace(launch, std::string("launch() {").size(),
                   "launch(" + parameters + ") {");
      loomc_module_t *module = nullptr;
      std::string error;
      const bool ok = hrx::loomify_gguf::LinkConfiguredProducts(
          context.get(), workspace.get(), text,
          {Runfile(
               std::string(
                   "lib/programs/ffn/testing/routed/grouped_generic_experts") +
               (bc ? ".loombc" : "_text.loom")),
           Runfile("lib/platforms/amdgpu/gfx11/targets.loom"),
           Runfile("lib/platforms/amdgpu/gfx11/wmma_abi.loombc")},
          {"probe"}, true, &module, &error);
      Owner<loomc_module_t, loomc_module_release> owner(module,
                                                        loomc_module_release);
      const bool expected = kind.rfind("valid", 0) == 0;
      EXPECT_EQ(ok, expected) << error;
      if (!expected) {
        EXPECT_EQ(module, nullptr);
        EXPECT_FALSE(error.empty());
      }
    }
  }
}
} // namespace
