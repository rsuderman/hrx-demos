// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/native_linking.h"
#include "gtest/gtest.h"
#include "loomc/compile.h"
#include "loomc/target/vm.h"
#include <memory>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
bool Ok(loomc_status_t status) {
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    const auto m = loomc_status_message(status);
    ADD_FAILURE() << std::string(m.data, m.size);
  }
  loomc_status_free(status);
  return ok;
}
TEST(ShippedQwenControl, ShippedQwenFullGenerationRootsCompileForVm) {
  // Keep the actual Serve root cohort: isolated renderer/helper compilation
  // does not prove that the maintained shared call boundaries converge.
  const std::vector<const char *> roots = {"step",
                                           "epoch",
                                           "encode_epoch",
                                           "publish_epoch",
                                           "encode_state",
                                           "resize_state",
                                           "prepare_input",
                                           "output_next",
                                           "complete_text",
                                           "render_tool",
                                           "model_name",
                                           "chat_reasoning",
                                           "chat_image_limits",
                                           "chat_begin",
                                           "chat_message",
                                           "chat_end",
                                           "parse_tools",
                                           "request_defaults",
                                           "request_options",
                                           "bind_request"};
  ASSERT_NE(std::getenv("TEST_SRCDIR"), nullptr);
  ASSERT_NE(std::getenv("TEST_WORKSPACE"), nullptr);
  const auto root =
      fs::path(std::getenv("TEST_SRCDIR")) / std::getenv("TEST_WORKSPACE");
  loomc_workspace_t *raw_workspace = nullptr;
  ASSERT_TRUE(Ok(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                        &raw_workspace)));
  std::unique_ptr<loomc_workspace_t, decltype(&loomc_workspace_release)>
      workspace(raw_workspace, loomc_workspace_release);
  std::vector<std::string> inputs;
  for (const char *path :
       {"llm/qwen/qwen_08b/control.loom", "llm/qwen/qwen_08b/config.loom",
        "llm/common/generation_control.loom"})
    inputs.push_back((root / "loom-pipeline" / path).string());
  inputs.push_back((root / "lib/serving/fixed_epoch_abi.loom").string());
  loomc_target_environment_t *raw_environment = nullptr;
  ASSERT_TRUE(Ok(loomc_target_environment_create_vm(loomc_allocator_system(),
                                                    &raw_environment)));
  std::unique_ptr<loomc_target_environment_t,
                  decltype(&loomc_target_environment_release)>
      environment(raw_environment, loomc_target_environment_release);
  loomc_context_target_options_t target_options{};
  target_options.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target_options.structure_size = sizeof(target_options);
  target_options.target_environment = environment.get();
  loomc_context_options_t context_options{};
  context_options.type = LOOMC_STRUCTURE_TYPE_CONTEXT_OPTIONS;
  context_options.structure_size = sizeof(context_options);
  context_options.next = &target_options;
  loomc_context_t *raw_context = nullptr;
  ASSERT_TRUE(Ok(loomc_context_create(&context_options,
                                      loomc_allocator_system(), &raw_context)));
  std::unique_ptr<loomc_context_t, decltype(&loomc_context_release)> vm_context(
      raw_context, loomc_context_release);
  loomc_module_t *raw_module = nullptr;
  std::string error;
  ASSERT_TRUE(hrx::loom::LinkConfiguredProducts(vm_context.get(),
                                                workspace.get(), "", inputs,
                                                roots, &raw_module, &error))
      << error;
  std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> module(
      raw_module, loomc_module_release);
  ASSERT_TRUE(hrx::loom::RequireRootDefinitions(vm_context.get(), module.get(),
                                                roots, &error))
      << error;
  loomc_target_profile_t *raw_profile = nullptr;
  ASSERT_TRUE(Ok(loomc_target_profile_select(
      environment.get(), loomc_make_cstring_view("vm:core"),
      loomc_allocator_system(), &raw_profile)));
  std::unique_ptr<loomc_target_profile_t,
                  decltype(&loomc_target_profile_release)>
      profile(raw_profile, loomc_target_profile_release);
  loomc_compiler_t *raw_compiler = nullptr;
  ASSERT_TRUE(Ok(loomc_compiler_create(
      vm_context.get(), nullptr, loomc_allocator_system(), &raw_compiler)));
  std::unique_ptr<loomc_compiler_t, decltype(&loomc_compiler_release)> compiler(
      raw_compiler, loomc_compiler_release);
  std::vector<loomc_string_view_t> root_views;
  for (const char *root : roots)
    root_views.push_back(loomc_make_cstring_view(root));
  loomc_emit_options_t emit{};
  emit.type = LOOMC_STRUCTURE_TYPE_EMIT_OPTIONS;
  emit.structure_size = sizeof(emit);
  emit.artifact_format = loomc_make_cstring_view(LOOMC_ARTIFACT_FORMAT_VM);
  loomc_compile_artifact_options_t options{};
  options.type = LOOMC_STRUCTURE_TYPE_COMPILE_ARTIFACT_OPTIONS;
  options.structure_size = sizeof(options);
  options.roots = root_views.data();
  options.root_count = root_views.size();
  options.target_profile = profile.get();
  options.emit_options = &emit;
  loomc_result_t *raw_result = nullptr;
  const auto status = loomc_compile_artifact(
      compiler.get(), workspace.get(), nullptr, module.get(), &options,
      loomc_allocator_system(), &raw_result);
  std::unique_ptr<loomc_result_t, decltype(&loomc_result_release)> result(
      raw_result, loomc_result_release);
  std::string diagnostics;
  if (result)
    for (size_t i = 0; i < loomc_result_diagnostic_count(result.get()); ++i) {
      const auto *diagnostic = loomc_result_diagnostic_at(result.get(), i);
      diagnostics.append(diagnostic->message.data, diagnostic->message.size)
          .append("\n");
    }
  ASSERT_TRUE(Ok(status)) << diagnostics;
  ASSERT_TRUE(result && loomc_result_succeeded(result.get())) << diagnostics;
  EXPECT_GT(loomc_result_artifact_count(result.get()), 0u);
}
} // namespace
