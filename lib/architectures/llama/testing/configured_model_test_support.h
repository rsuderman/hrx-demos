// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#ifndef HRX_SOLUTIONS_LIB_ARCHITECTURES_LLAMA_TESTING_CONFIGURED_MODEL_TEST_SUPPORT_H_
#define HRX_SOLUTIONS_LIB_ARCHITECTURES_LLAMA_TESTING_CONFIGURED_MODEL_TEST_SUPPORT_H_

#include "loom/ops/buffer/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loomc/compile.h"
#include "loomc/interop.h"
#include "loomc/link.h"
#include "loomc/pass.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/cmd/program.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/configuration_fixture.h"
#include "lib/loomify/testing/llama_f16_fixture.h"
#include "lib/loomify/testing/publication_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace hrx::loomify_gguf {

::testing::AssertionResult Ok(loomc_status_t status);
std::string Diagnostics(loomc_result_t *result);
void Compile(loomc_context_t *context, loomc_workspace_t *workspace,
             loomc_target_environment_t *environment, loomc_module_t *module,
             const char *name, bool expect_success = true);

enum class ProductForm { kBytecode, kSource };
enum class RoundtripPolicy { kBytecodeOnly, kSourceOnly, kBoth };
enum class CompilePolicy { kNone, kCompileBytecode };

struct BuildOptions {
  ProductForm product = ProductForm::kBytecode;
  RoundtripPolicy roundtrip = RoundtripPolicy::kBytecodeOnly;
  CompilePolicy compile = CompilePolicy::kNone;
};

class ConfiguredLlamaModelTest : public ::testing::Test {
protected:
  using Module =
      std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)>;

  void SetUp() override;
  void TearDown() override;
  std::string Text(const loom_module_t *module, loom_string_id_t id);
  const loom_op_t *Definition(const loom_module_t *module, const char *name);
  int64_t Constant(const loom_module_t *module, loom_value_id_t value);
  void InspectPrepared(loomc_module_t *module,
                       const model::ModelDescriptor &descriptor);
  void Link(const ConfigurationFacts &facts, const char *product, Module *out,
            bool success = true, const std::string &extra_source = {},
            const char *entry_symbol = "generated.llama_epoch");
  void Build(const model::ModelDescriptor &descriptor, uint64_t rows,
             BuildOptions options = {});

  loomc_target_environment_t *environment = nullptr;
  loomc_context_t *context = nullptr;
  loomc_workspace_t *workspace = nullptr;
  std::string root;
};

} // namespace hrx::loomify_gguf

#endif // HRX_SOLUTIONS_LIB_ARCHITECTURES_LLAMA_TESTING_CONFIGURED_MODEL_TEST_SUPPORT_H_
