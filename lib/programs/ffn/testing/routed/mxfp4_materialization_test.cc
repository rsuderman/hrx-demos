// Copyright 2026 AMD ROCm Software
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
TEST(Mxfp4Experts, FiniteTypedProfilePreservesEveryOperandExtent) {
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
         {"valid1", "valid17", "valid512", "capacity0", "capacity513",
          "count_short", "input_short", "ids_type", "gate_short", "up_long",
          "down_type", "gate_bias_rank", "up_bias_short", "down_bias_type",
          "output_short"}) {
      SCOPED_TRACE(kind + (bc ? "/BC" : "/SOURCE"));
      const int C = kind == "valid17"       ? 17
                    : kind == "valid512"    ? 512
                    : kind == "capacity0"   ? 0
                    : kind == "capacity513" ? 513
                                            : 1;
      const std::string c = std::to_string(C);
      std::vector<std::pair<std::string, std::string>> views = {
          {"count", kind == "count_short" ? "2xi32" : "3xi32"},
          {"input", c + (kind == "input_short" ? "x2879xf32" : "x2880xf32")},
          {"ids", c + (kind == "ids_type" ? "x4xf32" : "x4xi32")},
          {"gate", kind == "gate_short" ? "141004799xi8" : "141004800xi8"},
          {"up", kind == "up_long" ? "141004801xi8" : "141004800xi8"},
          {"down", kind == "down_type" ? "141004800xf32" : "141004800xi8"},
          {"gate_bias", kind == "gate_bias_rank" ? "92160xf32" : "32x2880xf32"},
          {"up_bias", kind == "up_bias_short" ? "32x2879xf32" : "32x2880xf32"},
          {"down_bias",
           kind == "down_bias_type" ? "32x2880xi32" : "32x2880xf32"},
          {"output",
           c + (kind == "output_short" ? "x4x2879xf32" : "x4x2880xf32")}};
      std::ostringstream source, call, types;
      std::string parameters;
      for (const auto &entry : views) {
        if (!parameters.empty())
          parameters += ",";
        parameters += "%" + entry.first + ":buffer";
      }
      source
          << R"(template.decl @llm.ffn.mxfp4_biased_experts(%C:index,%count:view<3xi32>,%input:view<[%C]x2880xf32>,%ids:view<[%C]x4xi32>,%gate:view<141004800xi8>,%up:view<141004800xi8>,%down:view<141004800xi8>,%gate_bias:view<32x2880xf32>,%up_bias:view<32x2880xf32>,%down_bias:view<32x2880xf32>,%output:view<[%C]x4x2880xf32>)
command.def public @probe() launch() {
)" << "  %C = index.constant "
          << C << " : index\n  %origin = index.constant 64 : offset\n";
      for (size_t i = 0; i < views.size(); ++i) {
        const auto &[name, shape] = views[i];
        source << "  %" << name << "v = buffer.view %" << name
               << "[%origin] : buffer -> view<" << shape << ">\n";
        if (i) {
          call << ",";
          types << ",";
        }
        call << "%" << name << "v";
        types << "view<" << shape << ">";
      }
      source << "  template.apply<@llm.ffn.mxfp4_biased_experts>(%C,"
             << call.str() << ") : (index," << types.str()
             << ")\n  command.return\n}\n";
      std::string text = source.str();
      const auto launch = text.find("launch() {");
      text.replace(launch, std::string("launch() {").size(),
                   "launch(" + parameters + ") {");
      loomc_module_t *module = nullptr;
      std::string error;
      const bool ok = hrx::loomify_gguf::LinkConfiguredProducts(
          context.get(), workspace.get(), text,
          {Runfile(std::string("lib/programs/ffn/mxfp4_biased_experts") +
                   (bc ? ".loombc" : "_text.loom")),
           Runfile("lib/platforms/amdgpu/gfx11/targets.loom")},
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
