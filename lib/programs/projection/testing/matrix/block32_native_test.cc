// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
// CPU-only command construction keeps zero-grid and allocation decisions
// visible.
#include "loomc/source.h"
#include "loomc/compile_report.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/cmd/program.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
std::string Message(loomc_status_t status) {
  auto view = loomc_status_message(status);
  std::string text(view.data ? view.data : "", view.size);
  loomc_status_free(status);
  return text;
}
::testing::AssertionResult Ok(loomc_status_t status) {
  return loomc_status_is_ok(status)
             ? ::testing::AssertionSuccess()
             : ::testing::AssertionFailure() << Message(status);
}
std::string Diagnostics(loomc_result_t *result) {
  std::string text;
  for (size_t i = 0; result && i < loomc_result_diagnostic_count(result); ++i) {
    const auto *d = loomc_result_diagnostic_at(result, i);
    text.append(d->message.data, d->message.size).append("\n");
  }
  return text;
}
TEST(Block32DownNative, ConstructsFullAndSuppressedCommandsWithoutDevice) {
  const auto allocator = loomc_allocator_system();
  loomc_target_environment_t *environment = nullptr;
  ASSERT_TRUE(
      Ok(loomc_target_environment_create_amdgpu(allocator, &environment)));
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.structure_size = sizeof(target);
  target.target_environment = environment;
  loomc_context_options_t context_options{};
  context_options.type = LOOMC_STRUCTURE_TYPE_CONTEXT_OPTIONS;
  context_options.structure_size = sizeof(context_options);
  context_options.next = &target;
  loomc_context_t *context = nullptr;
  ASSERT_TRUE(Ok(loomc_context_create(&context_options, allocator, &context)));
  loomc_workspace_t *workspace = nullptr;
  ASSERT_TRUE(Ok(loomc_workspace_create(nullptr, allocator, &workspace)));
  loomc_target_profile_t *profile = nullptr;
  ASSERT_TRUE(Ok(loomc_target_profile_select(
      environment, loomc_make_cstring_view("amdgpu:gfx11-generic"), allocator,
      &profile)));
  const char *runfiles = std::getenv("TEST_SRCDIR");
  const char *workspace_name = std::getenv("TEST_WORKSPACE");
  ASSERT_NE(runfiles, nullptr);
  ASSERT_NE(workspace_name, nullptr);
  const std::string base = std::string(runfiles) + "/" + workspace_name +
                           "/lib/programs/projection/testing/matrix/";
  for (const std::string form : {"text", "bc"}) {
    for (int tag : {6, 8}) {
      for (const std::string suffix :
           {"prepared_c64_a64", "complete_c64_a64",
            "complete_c64_a64_requested1", "routed_c64_a1", "routed_c64_a64",
            "routed_c128_a65", "routed_c16_a16", "routed_c65_a65",
            "routed_common_c64_a1", "routed_common_c64_a64",
            "routed_common_c128_a65", "routed_common_c16_a16",
            "routed_common_c65_a65"}) {
        const std::string name =
            "block32_down_q" + std::to_string(tag) + "_" + suffix + ".actual";
        SCOPED_TRACE(form + " " + name);
        loomc_module_t *module = nullptr;
        loomc_result_t *parsed = nullptr;
        const auto path = base + "block32_down_" + form + "_test_module.loombc";
        ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
            context, workspace, loomc_make_cstring_view(path.c_str()), nullptr,
            allocator, &module, &parsed)));
        ASSERT_TRUE(parsed && loomc_result_succeeded(parsed))
            << Diagnostics(parsed);
        loomc_result_release(parsed);
        loomc_compile_report_options_t report{};
        report.type = LOOMC_STRUCTURE_TYPE_COMPILE_REPORT_OPTIONS;
        report.structure_size = sizeof(report);
        report.mode = LOOMC_COMPILE_REPORT_MODE_DETAILS;
        loomc_cmd_program_module_options_t options{};
        options.type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_MODULE_OPTIONS;
        options.structure_size = sizeof(options);
        options.next = &report;
        const auto root = loomc_make_cstring_view(name.c_str());
        options.root_symbols = &root;
        options.root_symbol_count = 1;
        options.target_profile = profile;
        options.artifact_flags = LOOMC_EMIT_ARTIFACT_FLAG_TARGET_LISTING;
        std::vector<loomc_request_t *> requests;
        options.request_sink.publish = [](void *user,
                                          loomc_request_t *request) {
          static_cast<std::vector<loomc_request_t *> *>(user)->push_back(
              request);
          return loomc_ok_status();
        };
        options.request_sink.user_data = &requests;
        loomc_product_t *product = nullptr;
        loomc_result_t *result = nullptr;
        ASSERT_TRUE(Ok(loomc_cmd_program_product_build_module(
            workspace, module, &options, allocator, &product, &result)));
        ASSERT_TRUE(result && loomc_result_succeeded(result))
            << Diagnostics(result);
        ASSERT_NE(product, nullptr);
        // Bulk commands include the device-side indirect-grid producer as well
        // as prepare, MMA and raw fallback; its cost belongs to the operation.
        const bool routed = suffix.find("routed_") == 0;
        const bool static_raw = suffix == "routed_c16_a16" ||
                                suffix == "routed_c65_a65" ||
                                suffix == "routed_common_c16_a16" ||
                                suffix == "routed_common_c65_a65";
        EXPECT_EQ(requests.size(),
                  routed ? (static_raw ? 1u : 4u)
                         : (suffix.find("prepared_") == 0 ? 1u : 2u));
        std::cout << form << " " << name
                  << " kernel_requests=" << requests.size() << "\n";
        const char *output = std::getenv("TEST_UNDECLARED_OUTPUTS_DIR");
        ASSERT_NE(output, nullptr);
        for (size_t i = 0; i < loomc_result_artifact_count(result); ++i) {
          const auto *artifact = loomc_result_artifact_at(result, i);
          const std::string path = std::string(output) + "/" + form + "-q" +
                                   std::to_string(tag) + "-" + suffix + "-" +
                                   std::to_string(i) + ".txt";
          ASSERT_TRUE(Ok(loomc_artifact_write_to_path(
              artifact, loomc_make_cstring_view(path.c_str()), allocator)));
        }
        for (size_t i = 0; i < requests.size(); ++i) {
          const auto contents =
              loomc_source_contents(loomc_request_source(requests[i]));
          const std::string path = std::string(output) + "/" + form + "-q" +
                                   std::to_string(tag) + "-" + suffix +
                                   "-request" + std::to_string(i) + ".loombc";
          std::ofstream stream(path, std::ios::binary);
          stream.write(reinterpret_cast<const char *>(contents.data),
                       contents.data_length);
          ASSERT_TRUE(stream);
          loomc_request_release(requests[i]);
        }
        loomc_result_release(result);
        loomc_product_release(product);
        loomc_module_release(module);
      }
    }
  }
  loomc_target_profile_release(profile);
  loomc_workspace_release(workspace);
  loomc_context_release(context);
  loomc_target_environment_release(environment);
}
} // namespace
