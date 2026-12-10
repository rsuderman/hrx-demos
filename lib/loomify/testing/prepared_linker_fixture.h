// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PREPARED_LINKER_FIXTURE_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PREPARED_LINKER_FIXTURE_H_

#include "lib/loomify/linking.h"
#include "loomc/target/amdgpu.h"
#include "gtest/gtest.h"
#include <string_view>

namespace hrx::loomify_gguf::testing {

inline std::unique_ptr<PreparedNumericalLinker>
CreatePreparedAmdgpuLinker(std::string *error) {
  loomc_target_environment_t *raw = nullptr;
  auto status =
      loomc_target_environment_create_amdgpu(loomc_allocator_system(), &raw);
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    const auto message = loomc_status_message(status);
    error->assign(message.data, message.size);
  }
  loomc_status_free(status);
  std::unique_ptr<loomc_target_environment_t,
                  decltype(&loomc_target_environment_release)>
      environment(raw, loomc_target_environment_release);
  return ok ? PreparedNumericalLinker::Create(environment.get(), error)
            : nullptr;
}

inline void ExpectPreparedParity(PreparedNumericalLinker &linker,
                                 const std::string &configuration,
                                 const std::vector<std::string> &bytecode,
                                 const std::vector<const char *> &roots,
                                 const loomc_module_t *source) {
  std::string error;
  ASSERT_TRUE(linker.Prepare(bytecode, &error)) << error;
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(linker.Link(configuration, bytecode, roots, &raw, &error))
      << error;
  std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> module(
      raw, loomc_module_release);

  const auto launches = [](const loomc_module_t *product,
                           std::vector<std::string> *symbols) {
    loomc_source_t *raw_text = nullptr;
    auto status = loomc_module_serialize_text_to_source(
        product, nullptr, loomc_allocator_system(), &raw_text);
    const bool ok = loomc_status_is_ok(status);
    if (!ok) {
      const auto message = loomc_status_message(status);
      ADD_FAILURE() << std::string_view(message.data, message.size);
    }
    loomc_status_free(status);
    std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> text(
        raw_text, loomc_source_release);
    if (!ok)
      return false;
    const auto bytes = loomc_source_contents(text.get());
    std::string_view ir(reinterpret_cast<const char *>(bytes.data),
                        bytes.data_length);
    constexpr std::string_view op = "kernel.launch @";
    size_t offset = 0;
    while ((offset = ir.find(op, offset)) != std::string_view::npos) {
      offset += op.size();
      const auto limit = ir.find_first_of("[ \t\n", offset);
      symbols->emplace_back(ir.substr(offset, limit - offset));
    }
    return true;
  };
  // The two formats can print different SSA identifiers. Compare their
  // concrete kernel selections in execution order.
  std::vector<std::string> source_launches, bytecode_launches;
  ASSERT_TRUE(launches(source, &source_launches));
  ASSERT_TRUE(launches(module.get(), &bytecode_launches));
  EXPECT_FALSE(source_launches.empty());
  EXPECT_EQ(source_launches, bytecode_launches);
}

} // namespace hrx::loomify_gguf::testing
#endif // HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PREPARED_LINKER_FIXTURE_H_
