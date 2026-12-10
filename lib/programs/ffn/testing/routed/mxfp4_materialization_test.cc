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

TEST(Mxfp4Experts, PreparedGroup64ProfilesEnforcePhysicalExtents) {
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
  for (const std::string profile :
       {"mxfp4_gate_up", "mxfp4_down", "q4_geglu", "q8_down", "q5_down"}) {
    const bool biased = profile.find("mxfp4") == 0;
    const bool paired = profile == "mxfp4_gate_up" || profile == "q4_geglu";
    const int K = biased ? 2880 : paired ? 2816 : 704;
    const int N = biased ? 2880 : paired ? 704 : 2816;
    const int X = biased ? 32 : 128;
    const int max_g = biased ? 4096 : 12160;
    const int bytes = biased                 ? 141004800
                      : paired               ? 285474816
                      : profile == "q5_down" ? 174456832
                                             : 269615104;
    for (const bool bc : {false, true}) {
      for (const std::string kind :
           {"valid", "valid_min", "valid_max", "m0", "m513", "g65", "g_large",
            "tiles_short", "map_short", "input_type", "factors_rank",
            "weight_short", "weight_long", "bias_short", "output_short"}) {
        if (kind == "bias_short" && !biased)
          continue;
        SCOPED_TRACE(profile + "/" + kind + (bc ? "/BC" : "/SOURCE"));
        const int M = kind == "m0"          ? 0
                      : kind == "m513"      ? 513
                      : kind == "valid_max" ? 512
                      : kind == "valid_min" ? 1
                                            : 2;
        const int G = kind == "g65"         ? 65
                      : kind == "g_large"   ? max_g + 64
                      : kind == "valid_max" ? max_g
                      : kind == "valid_min" ? 64
                                            : 128;
        const int Q = G / 64;
        const std::string rows = std::to_string(paired ? M : G);
        std::vector<std::pair<std::string, std::string>> fields = {
            {"tiles",
             std::to_string(kind == "tiles_short" ? Q - 1 : Q) + "xi32"},
            {"map", std::to_string(kind == "map_short" ? G - 1 : G) + "xi32"},
            {"input", rows + "x" + std::to_string(K) +
                          (kind == "input_type" ? "xf32" : "xf16")},
            {"factors",
             rows + (kind == "factors_rank" ? "x1x2xf32" : "x2xf32")},
            {"weight", std::to_string(bytes + (kind == "weight_short"  ? -1
                                               : kind == "weight_long" ? 1
                                                                       : 0)) +
                           "xi8"}};
        if (biased && paired)
          fields.push_back({"up", std::to_string(bytes) + "xi8"});
        if (biased)
          fields.push_back(
              {"bias", std::to_string(X) + "x" +
                           std::to_string(kind == "bias_short" ? N - 1 : N) +
                           "xf32"});
        if (biased && paired)
          fields.push_back({"up_bias", std::to_string(X) + "x" +
                                           std::to_string(N) + "xf32"});
        fields.push_back(
            {"output", std::to_string(G) + "x" +
                           std::to_string(kind == "output_short" ? N - 1 : N) +
                           "xf32"});
        std::ostringstream text, parameters, values, types, declaration;
        text << "command.def public @probe() launch(";
        declaration << "template.decl @llm.ffn.grouped_half." << profile
                    << "(%G:index,%M:index,%Q:index,";
        for (size_t i = 0; i < fields.size(); ++i) {
          const auto &[name, shape] = fields[i];
          if (i) {
            parameters << ",";
            values << ",";
            types << ",";
            declaration << ",";
          }
          parameters << "%" << name << ":buffer";
          values << "%" << name << "v";
          types << "view<" << shape << ">";
          std::string expected = shape;
          if (name == "tiles")
            expected = "[%Q]xi32";
          else if (name == "map")
            expected = "[%G]xi32";
          else if (name == "input")
            expected = std::string(paired ? "[%M]" : "[%G]") + "x" +
                       std::to_string(K) + "xf16";
          else if (name == "factors")
            expected = std::string(paired ? "[%M]" : "[%G]") + "x2xf32";
          else if (name == "weight" || name == "up")
            expected = std::to_string(bytes) + "xi8";
          else if (name == "bias" || name == "up_bias")
            expected = std::to_string(X) + "x" + std::to_string(N) + "xf32";
          else if (name == "output")
            expected = "[%G]x" + std::to_string(N) + "xf32";
          declaration << "%" << name << ":view<" << expected << ">";
        }
        declaration << ")\n";
        text << parameters.str() << ") {\n%G=index.constant " << G
             << ":index\n%M=index.constant " << M
             << ":index\n%Q=index.constant " << Q
             << ":index\n%origin=index.constant 64:offset\n";
        for (const auto &[name, shape] : fields)
          text << "%" << name << "v=buffer.view %" << name
               << "[%origin]:buffer -> view<" << shape << ">\n";
        text << "template.apply<@llm.ffn.grouped_half." << profile
             << ">(%G,%M,%Q," << values.str() << "):(index,index,index,"
             << types.str() << ")\ncommand.return\n}\n";
        loomc_module_t *raw_module = nullptr;
        std::string error;
        const std::string suffix = bc ? ".loombc" : "_text.loom";
        const bool ok = hrx::loomify_gguf::LinkConfiguredProducts(
            context.get(), workspace.get(), declaration.str() + text.str(),
            {Runfile("lib/programs/ffn/grouped_half_experts" + suffix),
             Runfile(
                 "lib/platforms/amdgpu/gfx11/experts/grouped_half_implementation" +
                 suffix),
             Runfile("lib/platforms/amdgpu/gfx11/targets.loom")},
            {"probe"}, true, &raw_module, &error);
        Owner<loomc_module_t, loomc_module_release> module(
            raw_module, loomc_module_release);
        EXPECT_EQ(ok, kind.find("valid") == 0) << error;
      }
    }
  }
}

TEST(Mxfp4Experts, ComposedGroup64ProfilesAdmitOnlyCompleteOperands) {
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

  for (const int encoding : {39, 8, 6}) {
    const bool mx = encoding == 39;
    const int K = mx ? 2880 : 2816;
    const int T = mx ? 4 : 8;
    const std::string profile = mx              ? "mxfp4_experts"
                                : encoding == 6 ? "q4_q5_experts"
                                                : "q4_q8_experts";
    for (const bool bc : {false, true}) {
      for (const std::string kind :
           {"valid1", "valid64", "valid512", "m0", "m513", "count_short",
            "ids_type", "input_short", "gate_short", "down_long",
            "output_rank"}) {
        SCOPED_TRACE(profile + "/" + kind + (bc ? "/BC" : "/SOURCE"));
        const int M = kind == "valid64"    ? 64
                      : kind == "valid512" ? 512
                      : kind == "m0"       ? 0
                      : kind == "m513"     ? 513
                                           : 1;
        const std::string m = std::to_string(M), k = std::to_string(K),
                          t = std::to_string(T);
        const int gate_bytes = mx ? 141004800 : 285474816;
        const int down_bytes = mx              ? 141004800
                               : encoding == 6 ? 174456832
                                               : 269615104;
        std::vector<std::pair<std::string, std::string>> expected = {
            {"count", "3xi32"},
            {"ids", "[%M]x" + t + "xi32"},
            {"input", "[%M]x" + k + "xf32"},
            {"gate", std::to_string(gate_bytes) + "xi8"}};
        if (mx)
          expected.push_back({"up", "141004800xi8"});
        expected.push_back({"down", std::to_string(down_bytes) + "xi8"});
        if (mx)
          for (const std::string bias : {"bg", "bu", "bd"})
            expected.push_back({bias, "32x2880xf32"});
        expected.push_back({"output", "[%M]x" + t + "x" + k + "xf32"});
        std::ostringstream declaration, parameters, body, values, types;
        declaration << "template.decl @llm.ffn.grouped_half." << profile
                    << "(%M:index,";
        for (size_t i = 0; i < expected.size(); ++i) {
          const auto &[name, wanted] = expected[i];
          std::string actual = wanted;
          const auto marker = actual.find("[%M]");
          if (marker != std::string::npos)
            actual.replace(marker, 4, m);
          if (kind == "count_short" && name == "count")
            actual = "2xi32";
          if (kind == "ids_type" && name == "ids")
            actual = m + "x" + t + "xf32";
          if (kind == "input_short" && name == "input")
            actual = m + "x" + std::to_string(K - 1) + "xf32";
          if (kind == "gate_short" && name == "gate")
            actual = std::to_string(gate_bytes - 1) + "xi8";
          if (kind == "down_long" && name == "down")
            actual = std::to_string(down_bytes + 1) + "xi8";
          if (kind == "output_rank" && name == "output")
            actual = m + "x" + std::to_string(T * K) + "xf32";
          if (i) {
            declaration << ",";
            parameters << ",";
            values << ",";
            types << ",";
          }
          declaration << "%" << name << ":view<" << wanted << ">";
          parameters << "%" << name << ":buffer";
          body << "%" << name << "v=buffer.view %" << name
               << "[%origin]:buffer -> view<" << actual << ">\n";
          values << "%" << name << "v";
          types << "view<" << actual << ">";
        }
        declaration << ")\ncommand.def public @probe() launch("
                    << parameters.str() << ") {\n%M=index.constant " << M
                    << ":index\n%origin=index.constant 64:offset\n"
                    << body.str();
        declaration << "template.apply<@llm.ffn.grouped_half." << profile
                    << ">(%M," << values.str() << "):(index," << types.str()
                    << ")\ncommand.return\n}\n";
        const std::string suffix = bc ? ".loombc" : "_text.loom";
        loomc_module_t *raw_module = nullptr;
        std::string error;
        const bool ok = hrx::loomify_gguf::LinkConfiguredProducts(
            context.get(), workspace.get(), declaration.str(),
            {Runfile("lib/programs/ffn/grouped_half_experts" + suffix),
             Runfile(
                 "lib/platforms/amdgpu/gfx11/experts/grouped_half_implementation" +
                 suffix),
             Runfile("lib/platforms/amdgpu/gfx11/targets.loom")},
            {"probe"}, true, &raw_module, &error);
        Owner<loomc_module_t, loomc_module_release> module(
            raw_module, loomc_module_release);
        EXPECT_EQ(ok, kind.find("valid") == 0) << error;
        if (kind.find("valid") != 0) {
          EXPECT_EQ(raw_module, nullptr);
          EXPECT_FALSE(error.empty());
        }
      }
    }
  }
}

} // namespace
