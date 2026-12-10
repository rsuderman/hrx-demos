// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/linking.h"
#include "loomc/context.h"
#include "loomc/module.h"
#include "loomc/status.h"
#include "loomc/target/amdgpu.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {
template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Message(loomc_status_t status) {
  const auto m = loomc_status_message(status);
  std::string result(m.data ? m.data : "", m.size);
  loomc_status_free(status);
  return result;
}
std::string Runfile(const std::string &path) {
  return std::string(std::getenv("TEST_SRCDIR")) + "/" +
         std::getenv("TEST_WORKSPACE") + "/" + path;
}
std::string Probe(int bad_role) {
  const std::vector<std::string> names = {"ik", "ikn", "iq", "iqn", "kw",
                                          "kn", "vw",  "qw", "qn",  "ow"};
  const std::vector<std::string> types = {
      "128x2560xbf16", "128xf32",       "512x2560xbf16", "128xf32",
      "512x80x34xi8",  "256xf32",       "512x80x34xi8",  "12288x80x34xi8",
      "256xf32",       "2560x192x34xi8"};
  std::ostringstream s;
  s << "command.decl @qwen4exp_sparse_attention(%layer:offset) launch(%epoch:buffer,%rows:buffer,%input:buffer";
  for (size_t i = 0; i < names.size(); ++i)
    s << ",%" << names[i] << ":view<" << types[i] << ">";
  s << ",%state:buffer,%output:buffer)\ncommand.def public @probe.root() launch(%epoch:buffer,%rows:buffer,%input:buffer";
  for (const auto &name : names)
    s << ",%" << name << ":buffer";
  s << ",%state:buffer,%output:buffer) {\n%o=index.constant 0:offset\n";
  for (size_t i = 0; i < names.size(); ++i)
    s << "%v" << i << "=buffer.view %" << names[i] << "[%o]:buffer -> view<"
      << (int(i) == bad_role ? "1xi8" : types[i]) << ">\n";
  s << "command.launch @qwen4exp_sparse_attention[%o](%epoch,%rows,%input";
  for (size_t i = 0; i < names.size(); ++i)
    s << ",%v" << i;
  s << ",%state,%output):[offset](buffer,buffer,buffer";
  for (size_t i = 0; i < names.size(); ++i)
    s << ",view<" << (int(i) == bad_role ? "1xi8" : types[i]) << ">";
  s << ",buffer,buffer)\ncommand.return\n}\n";
  return s.str();
}
class SparseMaterialization : public ::testing::TestWithParam<bool> {};
TEST_P(SparseMaterialization, TypedProjectionRoles) {
  loomc_target_environment_t *raw_environment = nullptr;
  auto status = loomc_target_environment_create_amdgpu(loomc_allocator_system(),
                                                       &raw_environment);
  ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
  Owner<loomc_target_environment_t, loomc_target_environment_release>
      environment(raw_environment, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment.get();
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *raw_context = nullptr;
  status =
      loomc_context_create(&options, loomc_allocator_system(), &raw_context);
  ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
  Owner<loomc_context_t, loomc_context_release> context(raw_context,
                                                        loomc_context_release);
  loomc_workspace_t *raw_workspace = nullptr;
  status =
      loomc_workspace_create(nullptr, loomc_allocator_system(), &raw_workspace);
  ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      raw_workspace, loomc_workspace_release);
  std::vector<int> cases;
  for (int role = -1; role < 10; ++role)
    cases.push_back(role);
  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    SCOPED_TRACE(GetParam());
    const auto &c = cases[i];
    loomc_module_t *raw_module = nullptr;
    std::string error;
    const auto provider =
        Runfile(std::string("lib/programs/qwen4exp/testing/sparse_provider_") +
                (GetParam() ? "bc.loombc" : "text.loom"));
    const bool success = hrx::loomify_gguf::LinkConfiguredProducts(
        context.get(), workspace.get(), Probe(c), {provider}, {"probe.root"},
        true, &raw_module, &error);
    Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                       loomc_module_release);
    EXPECT_EQ(success, c < 0) << error;
    if (c >= 0) {
      EXPECT_EQ(raw_module, nullptr);
      EXPECT_FALSE(error.empty());
    }
  }
}
INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, SparseMaterialization,
                         ::testing::Bool());
} // namespace
