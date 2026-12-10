// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/architectures.h"
#include "lib/loomify/platforms.h"
#include "lib/loomify/schedule_router.h"
#include "tools/model/testing/inkling2_fixture.h"
#include "tools/model/testing/smollm3_fixture.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/configuration_fixture.h"
#include "lib/loomify/testing/qwen3_fixture.h"
#include "lib/loomify/testing/gemma3_fixture.h"
#include "lib/loomify/testing/lfm3_fixture.h"
#include "lib/loomify/testing/mellum_fixture.h"
#include "lib/loomify/testing/laguna_fixture.h"
#include "lib/loomify/testing/qwen2_fixture.h"
#include "lib/loomify/testing/phi3_fixture.h"
#include "lib/loomify/testing/publication_fixture.h"
#include "loomc/artifact.h"
#include "loomc/compile.h"
#include "loomc/context.h"
#include "loomc/interop.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loomc/module.h"
#include "loomc/module_config.h"
#include "loomc/result.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/cmd/program.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <set>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

namespace {
using namespace hrx::loomify_gguf;
namespace fs = std::filesystem;
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
using Module = Owner<loomc_module_t, loomc_module_release>;
constexpr const char *kAlignment =
    "llm.platform.projection.scaled_f16.row_alignment";
::testing::AssertionResult Ok(loomc_status_t status) {
  auto m = loomc_status_message(status);
  std::string message(m.data ? m.data : "", m.size);
  const bool ok = loomc_status_is_ok(status);
  loomc_status_free(status);
  return ok ? ::testing::AssertionSuccess()
            : ::testing::AssertionFailure() << message;
}
std::string Diagnostics(loomc_result_t *result) {
  std::string text;
  for (size_t i = 0; result && i < loomc_result_diagnostic_count(result); ++i) {
    const auto *d = loomc_result_diagnostic_at(result, i);
    text.append(d->message.data, d->message.size).append("\n");
  }
  return text;
}
std::string Read(const fs::path &path) {
  std::ifstream stream(path);
  EXPECT_TRUE(stream) << path;
  return {std::istreambuf_iterator<char>(stream), {}};
}

bool LinkConfiguredProductsWithMma(
    loomc_context_t *context, loomc_workspace_t *workspace,
    const std::string &configuration,
    const std::vector<std::string> &product_paths,
    const std::vector<const char *> &roots, bool normalize_numerical,
    loomc_module_t **out, std::string *error,
    bool *resources_unavailable = nullptr, bool *internal_error = nullptr,
    const hrx::loom::LateConfiguration &late = {},
    loomc_module_t *first_product = nullptr) {
  auto complete = product_paths;
  for (const auto &path : product_paths) {
    const auto marker = path.rfind("/lib/");
    if (marker == std::string::npos)
      continue;
    const auto provider =
        path.substr(0, marker) + "/lib/platforms/amdgpu/gfx11/wmma_abi.loom";
    if (std::find(complete.begin(), complete.end(), provider) == complete.end())
      complete.push_back(provider);
    break;
  }
  return hrx::loomify_gguf::LinkConfiguredProducts(
      context, workspace, configuration, complete, roots, normalize_numerical,
      out, error, resources_unavailable, internal_error, late, first_product);
}
// Shared synthetic H64 geometry; real checkpoint answers remain separate.
bool Qwen2H64Facts(hrx::model::ModelDescriptor *facts, std::string *error) {
  auto catalog = hrx::loomify_gguf::testing::qwen2::Catalog(1536, 1, 8960);
  for (auto &metadata : catalog.metadata) {
    if (metadata.key == "qwen2.embedding_length")
      metadata.scalar = uint64_t{896};
    if (metadata.key == "qwen2.attention.head_count")
      metadata.scalar = uint64_t{14};
  }
  uint64_t offset = 4096;
  for (auto &tensor : catalog.tensors) {
    for (auto &extent : tensor.normalized_extents)
      if (extent == 1536)
        extent = 896;
    if (tensor.name.find("attn_k.") != std::string::npos ||
        tensor.name.find("attn_v.") != std::string::npos)
      tensor.normalized_extents[tensor.rank == 2 ? 1 : 0] = 128;
    if (tensor.rank == 2)
      tensor.storage_type = 1;
    if (!hrx::model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0],
            tensor.rank == 2 ? tensor.normalized_extents[1] : 1,
            &tensor.byte_size)) {
      *error = "invalid synthetic H64 tensor extent";
      return false;
    }
    tensor.absolute_offset = offset;
    offset += (tensor.byte_size + 31) / 32 * 32;
  }
  return hrx::model::LoadModelDescriptor(catalog, facts, error);
}
class LinkedConfigTest : public ::testing::TestWithParam<bool> {
protected:
  Owner<loomc_target_environment_t, loomc_target_environment_release>
      environment{nullptr, loomc_target_environment_release};
  Owner<loomc_context_t, loomc_context_release> context{nullptr,
                                                        loomc_context_release};
  Owner<loomc_workspace_t, loomc_workspace_release> workspace{
      nullptr, loomc_workspace_release};
  fs::path root;
  std::string parse_error;
  std::optional<bool> format_override;
  bool Bytecode() const { return format_override.value_or(GetParam()); }

  void SetUp() override {
    ASSERT_NE(std::getenv("TEST_SRCDIR"), nullptr);
    ASSERT_NE(std::getenv("TEST_WORKSPACE"), nullptr);
    root = fs::path(std::getenv("TEST_SRCDIR")) / std::getenv("TEST_WORKSPACE");
    loomc_target_environment_t *e = nullptr;
    ASSERT_TRUE(Ok(
        loomc_target_environment_create_amdgpu(loomc_allocator_system(), &e)));
    environment.reset(e);
    loomc_context_target_options_t target{};
    target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target.structure_size = sizeof(target);
    target.target_environment = e;
    loomc_context_options_t options{};
    options.next = &target;
    loomc_context_t *c = nullptr;
    ASSERT_TRUE(
        Ok(loomc_context_create(&options, loomc_allocator_system(), &c)));
    context.reset(c);
    loomc_workspace_t *w = nullptr;
    ASSERT_TRUE(
        Ok(loomc_workspace_create(nullptr, loomc_allocator_system(), &w)));
    workspace.reset(w);
  }
  std::string Product(const std::string &relative) {
    if (const auto *baseline = std::getenv("LOOMIFY_LINKED_CONFIG_BASELINE"))
      return (fs::path(baseline) / relative).string();
    return (root / relative).string();
  }
  std::string Fragment(const char *directory, const char *name) {
    return Product(std::string(directory) + "/" + name +
                   (Bytecode() ? ".loombc" : "_text.loom"));
  }
  std::string SaveVariant(const std::string &text, const std::string &name) {
    const auto path = fs::path(std::getenv("TEST_TMPDIR")) /
                      (name + (Bytecode() ? ".loombc" : ".loom"));
    loomc_source_options_t options{};
    options.format = LOOMC_SOURCE_FORMAT_TEXT;
    options.storage = LOOMC_SOURCE_STORAGE_COPY;
    options.contents = loomc_make_byte_span(text.data(), text.size());
    loomc_source_t *s = nullptr;
    EXPECT_TRUE(
        Ok(loomc_source_create(&options, loomc_allocator_system(), &s)));
    Owner<loomc_source_t, loomc_source_release> source(s, loomc_source_release);
    loomc_module_t *m = nullptr;
    loomc_result_t *r = nullptr;
    const auto status = loomc_module_deserialize_from_source(
        context.get(), workspace.get(), s, nullptr, loomc_allocator_system(),
        &m, &r);
    Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
    Owner<loomc_module_t, loomc_module_release> module(m, loomc_module_release);
    const auto parsed_ok = Ok(status);
    parse_error = Diagnostics(r);
    if (!parsed_ok || !r || !loomc_result_succeeded(r)) {
      std::fprintf(stderr, "VARIANT_PARSE %s: %s\n", name.c_str(),
                   parse_error.c_str());
      return {}; // Invalid typed definitions may fail before native linking.
    }
    loomc_module_serialize_options_t serialize{};
    serialize.format =
        Bytecode() ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
    EXPECT_TRUE(Ok(loomc_module_serialize_to_path(
        m, &serialize, loomc_make_cstring_view(path.c_str()),
        loomc_allocator_system())));
    return path.string();
  }
  Module Link(const std::string &source,
              const std::vector<std::string> &products, bool expected = true,
              const char *expected_error = nullptr) {
    loomc_module_t *module = nullptr;
    std::string error;
    auto complete_products = products;
    complete_products.push_back(
        Product("lib/platforms/amdgpu/gfx11/wmma_abi.loom"));
    const bool success = LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), source, complete_products,
        {"proof.root"}, true, &module, &error);
    EXPECT_EQ(success, expected) << error;
    if (!expected) {
      EXPECT_EQ(module, nullptr);
      EXPECT_FALSE(error.empty());
      if (expected_error)
        EXPECT_NE(error.find(expected_error), std::string::npos) << error;
    }
    return Module(module, loomc_module_release);
  }
  std::string Text(loomc_module_t *module) {
    loomc_source_t *s = nullptr;
    EXPECT_TRUE(Ok(loomc_module_serialize_text_to_source(
        module, nullptr, loomc_allocator_system(), &s)));
    Owner<loomc_source_t, loomc_source_release> source(s, loomc_source_release);
    const auto bytes = loomc_source_contents(s);
    return {reinterpret_cast<const char *>(bytes.data), bytes.data_length};
  }
  void CheckArchitectureCaller(loomc_module_t *module, const std::string &root,
                               bool ffn) {
    loomc_module_interop_view_t view{};
    loomc_result_t *r = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module, loomc_allocator_system(), &view, &r)));
    Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
    ASSERT_TRUE(r && loomc_result_succeeded(r)) << Diagnostics(r);
    const auto constant = [&](loom_value_id_t value) -> int64_t {
      const auto *op = loom_value_def_op(loom_module_value(view.module, value));
      EXPECT_TRUE(op && loom_index_constant_isa(op));
      return op && loom_index_constant_isa(op)
                 ? loom_index_constant_value(op).i64
                 : -1;
    };
    const auto allocation = [&](loom_value_id_t value) -> int64_t {
      const auto *op = loom_value_def_op(loom_module_value(view.module, value));
      EXPECT_TRUE(op && loom_buffer_alloca_isa(op));
      return op && loom_buffer_alloca_isa(op)
                 ? constant(loom_buffer_alloca_byte_length(op))
                 : -1;
    };
    std::vector<std::vector<int64_t>> prepared, selected;
    size_t fused_preparations = 0;
    size_t logical_residual_stores = 0;
    size_t separate_residual_adds = 0;
    loom_value_id_t residual = {};
    bool found = false;
    std::function<void(const loom_region_t *)> walk = [&](const loom_region_t
                                                              *region) {
      for (size_t b = 0; b < region->block_count; ++b)
        for (const auto *op = region->blocks[b]->first_op; op;
             op = op->next_op) {
          if (loom_kernel_launch_isa(op)) {
            const auto name_view = loom_string_table_get(
                &view.module->strings,
                view.module->symbols
                    .entries[loom_kernel_launch_callee(op).symbol_id]
                    .name_id);
            const std::string name(name_view.data, name_view.size);
            const bool regular =
                name == "llm.platform.regular_projection.codec12" ||
                name == "llm.platform.regular_projection.codec14";
            if (regular) {
              const auto workloads = loom_kernel_launch_workloads(op);
              const auto args = loom_kernel_launch_arguments(op);
              ASSERT_EQ(workloads.count, 2u) << name;
              ASSERT_EQ(args.count, 9u) << name;
              EXPECT_EQ(constant(args.values[0]), 17);
              const int64_t rows = constant(args.values[1]);
              const int64_t width = constant(args.values[2]);
              const int64_t columns = constant(args.values[3]);
              EXPECT_EQ(constant(workloads.values[0]), rows);
              EXPECT_EQ(constant(workloads.values[1]), columns);
              EXPECT_EQ(allocation(args.values[8]), rows * columns * 4);
              selected.push_back({rows, width, columns});
            }
            if (name == "llm.platform.q4k_scaled_f16_add_logical_residual" ||
                name == "llm.platform.q6k_scaled_f16_add_logical_residual") {
              EXPECT_EQ(
                  name,
                  ffn ? "llm.platform.q6k_scaled_f16_add_logical_residual"
                      : "llm.platform.q4k_scaled_f16_add_logical_residual");
              const auto workloads = loom_kernel_launch_workloads(op);
              const auto args = loom_kernel_launch_arguments(op);
              ASSERT_EQ(workloads.count, 4u) << name;
              ASSERT_EQ(args.count, 9u) << name;
              for (size_t i = 0; i < workloads.count; ++i)
                EXPECT_EQ(constant(workloads.values[i]),
                          constant(args.values[i]));
              EXPECT_EQ(constant(args.values[0]), 17);
              const int64_t rows = constant(args.values[1]);
              const int64_t width = constant(args.values[2]);
              const int64_t columns = constant(args.values[3]);
              EXPECT_EQ(allocation(args.values[5]), rows * width * 2);
              EXPECT_EQ(allocation(args.values[6]), rows * 8);
              EXPECT_EQ(args.values[8], residual);
              selected.push_back({rows, width, columns});
              ++logical_residual_stores;
            }
            separate_residual_adds += name == "llm.decoder.residual";
            const bool prep = name == "llm.projection.prepare_scaled_f16";
            if (name == "llm.platform.paired_projection") {
              const auto workloads = loom_kernel_launch_workloads(op);
              const auto args = loom_kernel_launch_arguments(op);
              ASSERT_EQ(workloads.count, 6u);
              ASSERT_EQ(args.count, 12u);
              EXPECT_EQ(constant(args.values[0]), 12);
              EXPECT_EQ(constant(args.values[1]), 12);
              EXPECT_EQ(constant(args.values[2]), 17);
              const int64_t rows = constant(args.values[3]);
              const int64_t width = constant(args.values[4]);
              const int64_t columns = constant(args.values[5]);
              for (size_t i = 0; i < workloads.count; ++i)
                EXPECT_EQ(constant(workloads.values[i]),
                          constant(args.values[i]));
              EXPECT_EQ(allocation(args.values[11]), rows * columns * 4);
              selected.push_back({rows, width, columns});
            }
            const bool fused_prep = name == "llm.projection.rmsnorm_scaled_f16";
            const bool store = name == "llm.platform.q4k_scaled_f16_store" ||
                               name == "llm.platform.q6k_scaled_f16_store";
            const bool gated = name == "llm.platform.q4k_scaled_f16_swiglu";
            if (prep || fused_prep || store || gated) {
              const auto workloads = loom_kernel_launch_workloads(op);
              ASSERT_EQ(workloads.count, 3u) << name;
              std::vector<int64_t> shape;
              for (size_t i = 0; i < workloads.count; ++i)
                shape.push_back(constant(workloads.values[i]));
              const auto args = loom_kernel_launch_arguments(op);
              ASSERT_EQ(args.count, fused_prep ? 10u : gated ? 9u : 8u) << name;
              if (prep || fused_prep) {
                prepared.push_back(shape);
                fused_preparations += fused_prep;
                const size_t scales = fused_prep ? 8u : 6u;
                EXPECT_EQ(allocation(args.values[scales]), shape[1] * 8);
                EXPECT_EQ(allocation(args.values[scales + 1]),
                          shape[1] * shape[2] * 2);
                for (size_t i = 0; i < 3; ++i)
                  EXPECT_EQ(constant(args.values[i]), shape[i]);
              } else {
                selected.push_back(shape);
                EXPECT_EQ(allocation(args.values[args.count - 1]),
                          shape[0] * shape[2] * 4);
                for (size_t i = 0; i < 3; ++i)
                  EXPECT_EQ(constant(args.values[i]), shape[i]);
              }
            }
          }
          for (size_t i = 0; i < op->region_count; ++i)
            walk(loom_op_regions(op)[i]);
        }
    };
    for (size_t i = 0; i < view.module->symbols.count; ++i) {
      const auto &symbol = view.module->symbols.entries[i];
      const auto name =
          loom_string_table_get(&view.module->strings, symbol.name_id);
      if (std::string(name.data, name.size) == root) {
        ASSERT_TRUE(loom_command_def_isa(symbol.defining_op));
        found = true;
        const auto *body = loom_command_def_body(symbol.defining_op);
        const auto *entry = loom_region_const_entry_block(body);
        ASSERT_EQ(entry->arg_count, 5u);
        residual = loom_block_arg_id(entry, 1);
        walk(body);
      }
    }
    ASSERT_TRUE(found) << root;
    EXPECT_EQ(fused_preparations, ffn ? 1u : 0u);
    EXPECT_EQ(logical_residual_stores, 1u);
    EXPECT_EQ(separate_residual_adds, 0u);
    // Shapes come from the existing Qwen3ModelFacts fixture, while every
    // allocation/launch above is in the actual maintained architecture caller.
    EXPECT_EQ(prepared, (std::vector<std::vector<int64_t>>{
                            {17, 64, 1024}, {17, 64, ffn ? 3072 : 2048}}));
    EXPECT_EQ(selected,
              ffn ? (std::vector<std::vector<int64_t>>{{64, 1024, 3072},
                                                       {64, 3072, 1024}})
                  : (std::vector<std::vector<int64_t>>{{64, 1024, 2048},
                                                       {64, 1024, 1024},
                                                       {64, 1024, 1024},
                                                       {64, 2048, 1024}}));
  }
  int64_t FirstAllocation(loomc_module_t *module) {
    loomc_module_interop_view_t view{};
    loomc_result_t *r = nullptr;
    EXPECT_TRUE(Ok(loomc_module_get_interop_view(
        module, loomc_allocator_system(), &view, &r)));
    Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
    EXPECT_TRUE(r && loomc_result_succeeded(r)) << Diagnostics(r);
    for (size_t i = 0; i < view.module->symbols.count; ++i) {
      const auto &symbol = view.module->symbols.entries[i];
      const auto name =
          loom_string_table_get(&view.module->strings, symbol.name_id);
      if (std::string(name.data, name.size) != "proof.root")
        continue;
      const auto *block = loom_region_const_entry_block(
          loom_command_def_body(symbol.defining_op));
      for (auto *op = block->first_op; op; op = op->next_op) {
        if (!loom_buffer_alloca_isa(op))
          continue;
        const auto value = loom_buffer_alloca_byte_length(op);
        const auto *constant =
            loom_value_def_op(loom_module_value(view.module, value));
        EXPECT_TRUE(constant && loom_index_constant_isa(constant));
        if (!constant || !loom_index_constant_isa(constant))
          return -1;
        return loom_index_constant_value(constant).i64;
      }
    }
    ADD_FAILURE() << "Missing actual root allocation";
    return -1;
  }
  std::string MatrixRoot(int rows, int columns = 256, int width = 256,
                         int tag = 12) {
    std::ostringstream s;
    for (const auto *format :
         {"q4k", "q5k", "q6k", "q8_0", "q5_0", "q4_0", "q4_1", "iq4_xs",
          "iq4_nl", "iq3_s", "q5_1", "iq2_s", "q3k", "q1_0"})
      s << "config.def @ggml.linear_" << format
        << "_q8_1_x4.token_capacity = 512 : index\n"
        << "config.def @ggml.linear_" << format
        << "_q8_1_x4.output_capacity = 256 : index\n";
    s << "config.def @ggml.quantize_q8_1_x4.group_capacity = 1024 : index\n"
      << "func.decl pure @llm.projection.matrix_output_rows(%rows:index)->(index)\n"
      << "template.decl @llm.projection.matrix(%T:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n"
      << "command.def public @proof.root() launch(%count:buffer,%input:buffer,%weight:buffer) {\n"
      << "%T = index.constant " << rows << " : index\n"
      << "%K = index.constant " << width << " : index\n%N = index.constant "
      << columns << " : index\n%tag = index.constant " << tag
      << " : index\n%B = index.constant "
      << width / 256 * columns * (tag == 14 ? 210 : 144) << " : index\n"
      << "%origin = index.constant 0 : offset\n%word = index.constant 4 : offset\n"
      << "%P = func.call pure @llm.projection.matrix_output_rows(%T):(index)->(index)\n"
      << "%elements = index.mul %P, %N : index\n"
      << "%bytes = index.scale %elements,%word : index,offset -> offset\n"
      << "%output = buffer.alloca<global> align(256) %bytes : buffer\n"
      << "%w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>\n"
      << "template.apply<@llm.projection.matrix>(%T,%K,%N,%tag,%B,%count,%input,%w,%output):(index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
      << "command.return\n}\n";
    return s.str();
  }
  std::vector<std::string> MatrixProducts(const std::string &variant = {}) {
    return {
        Fragment("lib/programs/projection", "packed"),
        Fragment("lib/programs/projection", "prepared_rows"),
        Fragment("lib/programs/projection", "matrix"),
        Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
        variant.empty()
            ? Product(
                  "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
            : variant};
  }
  std::string MatrixVariant(const std::string &config) {
    // Mutate only the fact in the actual merged product, retaining all leaf
    // definitions and native-MERGE declaration coalescing.
    auto text =
        Read(root /
             "lib/platforms/amdgpu/gfx11/projection/implementation_text.loom");
    const auto begin =
        text.find(std::string("config.def @") + kAlignment + " = ");
    EXPECT_NE(begin, std::string::npos);
    if (begin == std::string::npos)
      return {};
    const auto end = text.find('\n', begin);
    text.replace(begin, end - begin, config);
    return SaveVariant(text, "matrix-variant");
  }
  std::string DecodeRowsVariant() {
    auto text =
        Read(root /
             "lib/platforms/amdgpu/gfx11/projection/implementation_text.loom");
    const std::string name = "llm.platform.projection.decode_rows_enabled";
    const auto begin = text.find(std::string("config.def @") + name + " = ");
    EXPECT_NE(begin, std::string::npos);
    if (begin == std::string::npos)
      return {};
    const auto end = text.find('\n', begin);
    text.replace(begin, end - begin,
                 std::string("config.def @") + name +
                     " = 1 : %enabled: index where [range(%enabled, 0, 1)]");
    return SaveVariant(text, "decode-rows-variant");
  }
  std::string MatrixContractVariant(const std::string &definition) {
    auto text =
        Read(root /
             "lib/platforms/amdgpu/gfx11/projection/implementation_text.loom");
    const auto begin = text.find(
        "template.def<@llm.platform.projection.scaled_f16.output_contract>");
    EXPECT_NE(begin, std::string::npos);
    if (begin == std::string::npos)
      return {};
    const auto end = text.find('}', begin);
    EXPECT_NE(end, std::string::npos);
    if (end == std::string::npos)
      return {};
    text.replace(begin, end + 1 - begin, definition);
    return SaveVariant(text, "matrix-contract-variant");
  }
  std::string MatrixCompositionRoot(int rows, bool gated,
                                    bool mixed_fallback = false) {
    auto source = MatrixRoot(rows);
    source.resize(
        source.find("func.decl pure @llm.projection.matrix_output_rows"));
    std::ostringstream s;
    s << source;
    const std::string qkv =
        mixed_fallback ? "matrix_qkv_fallback" : "matrix_qkv";
    if (gated)
      s << "template.decl @llm.projection.gated_matrix(%T:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n";
    else
      s << "template.decl @llm.projection." << qkv
        << "(%T:index,%K:index,%Q:index,%KV:index,%qt:index,%kt:index,%vt:index,%QB:index,%KB:index,%VB:index,%count:buffer,%input:buffer,%qw:view<[%QB]xi8>,%kw:view<[%KB]xi8>,%vw:view<[%VB]xi8>,%q:buffer,%k:buffer,%v:buffer)\n";
    s << "command.def public @proof.root() launch(%count:buffer,%input:buffer,%weight:buffer,%q:buffer,%k:buffer,%v:buffer) {\n"
      << "%T = index.constant " << rows << " : index\n"
      << "%K = index.constant 256 : index\n%N = index.constant 256 : index\n"
      << "%tag = index.constant 12 : index\n%B = index.constant 36864 : index\n"
      << "%origin = index.constant 0 : offset\n"
      << "%w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>\n";
    if (gated)
      s << "template.apply<@llm.projection.gated_matrix>(%T,%K,%N,%tag,%tag,%B,%B,%count,%input,%w,%w,%q):(index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,buffer)\n";
    else if (mixed_fallback)
      s << "%tag_k = index.constant 13 : index\n%tag_v = index.constant 8 : index\n"
        << "%KB = index.constant 45056 : index\n%VB = index.constant 69632 : index\n"
        << "%wk = buffer.view %weight[%origin] : buffer -> view<[%KB]xi8>\n"
        << "%wv = buffer.view %weight[%origin] : buffer -> view<[%VB]xi8>\n"
        << "template.apply<@llm.projection.matrix_qkv_fallback>(%T,%K,%N,%N,%tag,%tag_k,%tag_v,%B,%KB,%VB,%count,%input,%w,%wk,%wv,%q,%k,%v):(index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%KB]xi8>,view<[%VB]xi8>,buffer,buffer,buffer)\n";
    else
      s << "template.apply<@llm.projection.matrix_qkv>(%T,%K,%N,%N,%tag,%tag,%tag,%B,%B,%B,%count,%input,%w,%w,%w,%q,%k,%v):(index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,view<[%B]xi8>,buffer,buffer,buffer)\n";
    s << "command.return\n}\n";
    return s.str();
  }
  std::string H128Root(int rows, int qh, int kh, int capacity = 4096,
                       int pool = 8192, bool native_or_scalar = false,
                       const char *scale = "0.088388346135616302") {
    std::ostringstream s;
    s << "template.decl @llm.decoder.attend_h128(%R:index,%Q:index,%K:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
      << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {\n"
      << "%R = index.constant " << rows << " : index\n"
      << "%Q = index.constant " << qh << " : index\n"
      << "%K = index.constant " << kh << " : index\n"
      << "%layer = index.constant 1 : index\n%layers = index.constant 2 : index\n"
      << "%C = index.constant " << capacity << " : index\n%P = index.constant "
      << pool << " : index\n"
      << "%scale = scalar.constant " << scale << " : f32\n"
      << "%cb = index.constant 1284 : offset\n%co = index.constant 12 : offset\n%mo = index.constant 2048 : offset\n"
      << "template.apply<@llm.decoder.attend_h128>(%R,%Q,%K,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out):(index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
      << "command.return\n}\n";
    auto text = s.str();
    if (native_or_scalar) {
      const std::string old_symbol = "@llm.decoder.attend_h128";
      const std::string new_symbol = "@llm.attention.decode_native_or_scalar";
      for (size_t at = 0;
           (at = text.find(old_symbol, at)) != std::string::npos;)
        text.replace(at, old_symbol.size(), new_symbol);
      text.insert(text.find("(%R:index") + 1, "%H:index,");
      text.insert(text.find("%R = index.constant"),
                  "%H = index.constant 128 : index\n");
      text.insert(text.find(">(%R,") + 2, "%H,");
      text.insert(text.find("):(index") + 3, "index,");
    }
    return text;
  }
  std::string H64Root(int rows, int qh, int kh, int capacity = 512,
                      int pool = 512, bool native_or_scalar = false) {
    auto text = H128Root(rows, qh, kh, capacity, pool);
    const std::string old = "attend_h128";
    for (size_t at = 0; (at = text.find(old, at)) != std::string::npos;)
      text.replace(at, old.size(), "attend_h64");
    const auto scale = text.find("0.088388346135616302");
    EXPECT_NE(scale, std::string::npos);
    if (scale != std::string::npos)
      text.replace(scale, std::string("0.088388346135616302").size(), "0.125");
    if (native_or_scalar) {
      const std::string old_symbol = "@llm.decoder.attend_h64";
      const std::string new_symbol = "@llm.attention.decode_native_or_scalar";
      for (size_t at = 0;
           (at = text.find(old_symbol, at)) != std::string::npos;)
        text.replace(at, old_symbol.size(), new_symbol);
      const auto declaration = text.find("(%R:index");
      text.insert(declaration + 1, "%H:index,");
      const auto body = text.find("%R = index.constant");
      text.insert(body, "%H = index.constant 64 : index\n");
      const auto call = text.find(">(%R,");
      text.insert(call + 2, "%H,");
      const auto types = text.find("):(index");
      text.insert(types + 3, "index,");
    }
    return text;
  }
  std::vector<std::string> H128Products(bool selected) {
    std::vector<std::string> products{
        Fragment("lib/architectures/qwen3", "implementation"),
        Product("lib/platforms/amdgpu/gfx11/targets.loombc")};
    if (selected) {
      // Canonical platform composition provides the common descriptor once.
      products.push_back(Product(
          "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
      products.push_back(Fragment("lib/platforms/amdgpu/gfx11",
                                  "attention_h128_implementation"));
    }
    return products;
  }
  std::string AttentionRoot(int rows, bool spans) {
    ConfigurationFacts facts;
    std::string error;
    EXPECT_TRUE(
        DeriveConfiguration(hrx::loomify_gguf::testing::QwenModelFacts(),
                            "fixture", {uint64_t(rows), 512}, &facts, &error))
        << error;
    std::ostringstream s;
    s << facts.source;
    if (spans)
      s << "kernel.decl @qwen38_attention_spans_f16_wmma(%T:index,%S:index) launch(%epoch:buffer,%rows:buffer,%origin:offset,%query:buffer,%gate:buffer,%state:buffer,%output:buffer)\n";
    else
      s << "kernel.decl @qwen38_attention_prefill_f16_wmma(%T:index) launch(%control:buffer,%query:buffer,%gate:buffer,%key:buffer,%value:buffer,%output:buffer)\n";
    s << "command.def public @proof.root() launch(%a:buffer,%b:buffer,%c:buffer,%d:buffer,%e:buffer,%f:buffer) {\n"
      << "%T = index.constant " << rows << " : index\n";
    if (spans)
      s << "%S = index.constant 1 : index\n%origin = index.constant 0 : offset\n"
        << "kernel.launch @qwen38_attention_spans_f16_wmma[%T,%S](%a,%b,%origin,%c,%d,%e,%f):[index,index](buffer,buffer,offset,buffer,buffer,buffer,buffer)\n";
    else
      s << "kernel.launch @qwen38_attention_prefill_f16_wmma[%T](%a,%b,%c,%d,%e,%f):[index](buffer,buffer,buffer,buffer,buffer,buffer)\n";
    s << "command.return\n}\n";
    return s.str();
  }
  std::vector<std::string> AttentionProducts(const std::string &variant = {}) {
    return {
        Fragment("lib/architectures/qwen35", "implementation"),
        Product("lib/platforms/amdgpu/gfx11/projection/implementation.loombc"),
        Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
        variant.empty()
            ? Product(
                  "lib/platforms/amdgpu/gfx11/attention_h256_implementation.loombc")
            : variant};
  }
  std::string AttentionVariant(const std::string &config) {
    return SaveVariant(
        config + "\n" +
            Read(root /
                 "lib/platforms/amdgpu/gfx11/attention_h256_schedule.loom"),
        "attention-variant");
  }
  void CheckExecutionRows(loomc_module_t *module, int64_t rows) {
    loomc_module_interop_view_t view{};
    loomc_result_t *raw = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module, loomc_allocator_system(), &view, &raw)));
    Owner<loomc_result_t, loomc_result_release> result(raw,
                                                       loomc_result_release);
    ASSERT_TRUE(raw && loomc_result_succeeded(raw)) << Diagnostics(raw);
    size_t embeddings = 0;
    std::function<void(const loom_region_t *)> walk =
        [&](const loom_region_t *region) {
          for (size_t b = 0; b < region->block_count; ++b)
            for (const auto *op = region->blocks[b]->first_op; op;
                 op = op->next_op) {
              if (loom_kernel_launch_isa(op)) {
                const auto symbol = loom_kernel_launch_callee(op).symbol_id;
                const auto name = loom_string_table_get(
                    &view.module->strings,
                    view.module->symbols.entries[symbol].name_id);
                if (std::set<std::string>{"llm.embedding.ordinary_f32_kernel",
                                          "llm.token_embedding_epoch_f32",
                                          "gemma3_token_embedding_epoch_q8_f32"}
                        .count(std::string(name.data, name.size))) {
                  const auto workloads = loom_kernel_launch_workloads(op);
                  ASSERT_EQ(workloads.count, 1u);
                  const auto *value = loom_value_def_op(
                      loom_module_value(view.module, workloads.values[0]));
                  ASSERT_TRUE(value && loom_index_constant_isa(value));
                  EXPECT_EQ(loom_index_constant_value(value).i64, rows);
                  ++embeddings;
                }
              }
              for (size_t i = 0; i < op->region_count; ++i)
                walk(loom_op_regions(op)[i]);
            }
        };
    for (size_t i = 0; i < view.module->symbols.count; ++i) {
      const auto *op = view.module->symbols.entries[i].defining_op;
      if (op && loom_command_def_isa(op))
        walk(loom_command_def_body(op));
    }
    EXPECT_GT(embeddings, 0u);
  }
  void Observe(loomc_module_t *module, const std::string &name, bool compile,
               const std::vector<uint32_t> &expected_grid = {},
               const std::string &root_name = "proof.root",
               bool export_proof = true, bool counted_projection = false,
               const char *target_selector = "amdgpu:gfx1100") {
    const char *directory =
        export_proof ? std::getenv("LOOMIFY_LINKED_CONFIG_PROOF_DIR") : nullptr;
    const auto output =
        directory
            ? fs::path(directory) / (name + (Bytecode() ? "-bc" : "-source"))
            : fs::path();
    if (directory) {
      fs::create_directories(output);
      for (const auto format :
           {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
        loomc_module_serialize_options_t options{};
        options.format = format;
        const auto path =
            output / (format == LOOMC_SOURCE_FORMAT_TEXT ? "module.loom"
                                                         : "module.loombc");
        ASSERT_TRUE(Ok(loomc_module_serialize_to_path(
            module, &options, loomc_make_cstring_view(path.c_str()),
            loomc_allocator_system())));
      }
    }
    // Compile the reloaded final product, not merely its in-memory precursor.
    loomc_module_serialize_options_t roundtrip_options{};
    roundtrip_options.format =
        Bytecode() ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
    loomc_source_t *roundtrip_source = nullptr;
    ASSERT_TRUE(Ok(loomc_module_serialize_to_source(module, &roundtrip_options,
                                                    loomc_allocator_system(),
                                                    &roundtrip_source)));
    Owner<loomc_source_t, loomc_source_release> retained(roundtrip_source,
                                                         loomc_source_release);
    loomc_module_t *roundtrip_module = nullptr;
    loomc_result_t *roundtrip_result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context.get(), workspace.get(), roundtrip_source, nullptr,
        loomc_allocator_system(), &roundtrip_module, &roundtrip_result)));
    Module reloaded(roundtrip_module, loomc_module_release);
    Owner<loomc_result_t, loomc_result_release> reloaded_result(
        roundtrip_result, loomc_result_release);
    ASSERT_TRUE(roundtrip_result && loomc_result_succeeded(roundtrip_result))
        << Diagnostics(roundtrip_result);
    module = reloaded.get();
    if (root_name.rfind("validated.qwen3.", 0) == 0)
      CheckArchitectureCaller(module, root_name,
                              root_name == "validated.qwen3.ffn0");
    const auto text = Text(module);
    EXPECT_EQ(text.find("config.get @llm.platform."), std::string::npos);
    loomc_target_profile_t *p = nullptr;
    ASSERT_TRUE(Ok(loomc_target_profile_select(
        environment.get(), loomc_make_cstring_view(target_selector),
        loomc_allocator_system(), &p)));
    Owner<loomc_target_profile_t, loomc_target_profile_release> profile(
        p, loomc_target_profile_release);
    const auto symbol = loomc_make_cstring_view(root_name.c_str());
    std::vector<loomc_request_t *> raw_requests;
    loomc_cmd_program_module_options_t options{};
    options.root_symbols = &symbol;
    options.root_symbol_count = 1;
    options.target_profile = p;
    options.artifact_flags = LOOMC_EMIT_ARTIFACT_FLAG_TARGET_LISTING;
    options.request_sink.publish = [](void *user, loomc_request_t *request) {
      static_cast<std::vector<loomc_request_t *> *>(user)->push_back(request);
      return loomc_ok_status();
    };
    options.request_sink.user_data = &raw_requests;
    loomc_product_t *product = nullptr;
    loomc_result_t *r = nullptr;
    const auto status = loomc_cmd_program_product_build_module(
        workspace.get(), module, &options, loomc_allocator_system(), &product,
        &r);
    Owner<loomc_product_t, loomc_product_release> program(
        product, loomc_product_release);
    Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
    std::vector<Owner<loomc_request_t, loomc_request_release>> requests;
    for (auto *request : raw_requests)
      requests.emplace_back(request, loomc_request_release);
    ASSERT_TRUE(Ok(status));
    ASSERT_TRUE(r && loomc_result_succeeded(r)) << Diagnostics(r);
    ASSERT_FALSE(requests.empty());
    ASSERT_EQ(loomc_cmd_program_product_program_count(product), 1u);
    loomc_cmd_program_t executable{};
    ASSERT_TRUE(loomc_cmd_program_product_program_at(product, 0, &executable));
    EXPECT_EQ(std::string(executable.symbol.data, executable.symbol.size),
              root_name);
    EXPECT_GT(executable.entry_requirement_count, 0u);
    if (name.rfind("ordinary-singleton-", 0) == 0 ||
        name.rfind("ordinary-small-shape-", 0) == 0) {
      std::set<std::string> selected;
      for (size_t i = 0; i < executable.entry_requirement_count; ++i) {
        loomc_cmd_entry_requirement_t entry{};
        ASSERT_TRUE(loomc_cmd_program_product_entry_requirement_at(
            product, executable.entry_requirement_ordinals[i], &entry));
        selected.emplace(entry.symbol.data, entry.symbol.size);
      }
      for (const auto &entry : selected) {
        EXPECT_EQ(entry.find("scaled_f16"), std::string::npos) << entry;
        EXPECT_EQ(entry.find("q1_0_cohort"), std::string::npos) << entry;
      }
      EXPECT_TRUE(
          std::any_of(selected.begin(), selected.end(), [&](const auto &entry) {
            return entry.find("ggml_linear_") != std::string::npos;
          }));
    }
    if (name.rfind("softplus-prefill-", 0) == 0 ||
        name.rfind("window-prefill-gqa8-", 0) == 0 ||
        name.rfind("ordinary-prefill-gqa", 0) == 0 ||
        name.rfind("gated-prefill-", 0) == 0) {
      const std::string expected =
          name.rfind("softplus-prefill-", 0) == 0
              ? "flash_prefill_h128_gqa8_softplus_window_bulk"
          : name.rfind("window-prefill-gqa8-", 0) == 0
              ? "flash_prefill_h128_gqa8_window_bulk"
          : name.rfind("gated-prefill-", 0) == 0
              ? "flash_prefill_h128_gqa4_sigmoid_bulk"
          : name.rfind("ordinary-prefill-gqa3-h128-", 0) == 0
              ? "flash_prefill_h128_gqa3_precise_bulk"
          : name.rfind("ordinary-prefill-gqa1-h128-", 0) == 0
              ? "flash_prefill_h128_gqa1_precise_bulk"
          : name.rfind("ordinary-prefill-gqa7-h128-", 0) == 0
              ? "flash_prefill_h128_gqa7_precise_bulk"
          : name.rfind("ordinary-prefill-gqa7-", 0) == 0
              ? "flash_prefill_h64_gqa7_precise_bulk"
          : name.rfind("ordinary-prefill-gqa4-h64-", 0) == 0
              ? "flash_prefill_h64_gqa4_precise_bulk"
          : name.rfind("ordinary-prefill-gqa2-", 0) == 0
              ? "flash_prefill_h128_gqa2_precise_bulk"
          : name.rfind("ordinary-prefill-gqa8-", 0) == 0
              ? "flash_prefill_h128_gqa8_precise_bulk"
          : name.rfind("ordinary-prefill-gqa4-", 0) == 0
              ? "flash_prefill_h128_gqa4_precise_bulk"
              : "flash_prefill_h128_gqa6_precise_bulk";
      std::set<std::string> selected;
      for (size_t i = 0; i < executable.entry_requirement_count; ++i) {
        loomc_cmd_entry_requirement_t entry{};
        ASSERT_TRUE(loomc_cmd_program_product_entry_requirement_at(
            product, executable.entry_requirement_ordinals[i], &entry));
        selected.emplace(entry.symbol.data, entry.symbol.size);
      }
      EXPECT_TRUE(std::any_of(selected.begin(), selected.end(),
                              [&](const auto &symbol) {
                                return symbol.find(expected) !=
                                       std::string::npos;
                              }))
          << expected;
      if (name.rfind("softplus-prefill-", 0) == 0)
        EXPECT_TRUE(std::any_of(
            selected.begin(), selected.end(), [](const auto &symbol) {
              return symbol.find(
                         "flash_prefill_h128_gqa6_softplus_window_bulk") !=
                     std::string::npos;
            }));
      if (name.rfind("gated-prefill-", 0) == 0)
        EXPECT_TRUE(std::any_of(
            selected.begin(), selected.end(), [](const auto &symbol) {
              return symbol.find(
                         "flash_prefill_h128_gqa4_sigmoid_window_bulk") !=
                     std::string::npos;
            }));
      if (directory) {
        std::ofstream entries(output / "selected-entries.txt");
        for (const auto &symbol : selected)
          entries << symbol << '\n';
      }
    }
    if (name.rfind("inkling-direct-decode-", 0) == 0) {
      std::set<std::string> selected;
      for (size_t i = 0; i < executable.entry_requirement_count; ++i) {
        loomc_cmd_entry_requirement_t entry{};
        ASSERT_TRUE(loomc_cmd_program_product_entry_requirement_at(
            product, executable.entry_requirement_ordinals[i], &entry));
        selected.emplace(entry.symbol.data, entry.symbol.size);
      }
      for (const char *required :
           {"situ_gate_up_decode", "situ_down_decode", "combine_decode"})
        EXPECT_TRUE(std::any_of(selected.begin(), selected.end(),
                                [&](const auto &symbol) {
                                  return symbol.find(required) !=
                                         std::string::npos;
                                }))
            << required;
      for (const auto &symbol : selected)
        for (const char *forbidden :
             {"compressed_mma", "group_counts", "group_offsets", "group_pack",
              "prepare_grouped_scaled_f16", "situ_grouped", "combine_grouped",
              "q8_scaled_f16_store", "prepare_scaled_f16"})
          EXPECT_EQ(symbol.find(forbidden), std::string::npos) << symbol;
      if (directory) {
        std::ofstream entries(output / "selected-entries.txt");
        for (const auto &symbol : selected)
          entries << symbol << '\n';
      }
    }
    if (directory) {
      const auto path = output / "command-program.bin";
      ASSERT_TRUE(Ok(loomc_artifact_write_to_path(
          &executable.artifact, loomc_make_cstring_view(path.c_str()),
          loomc_allocator_system())));
    }
    // Public diagnostic listing replaces removed arbitrary-dispatch reflection.
    // Preserve the complete listing and command image for exact B0/C ABI,
    // operand, buffer binding, ordering and transient-storage comparisons.
    std::string listing;
    size_t listing_count = 0;
    for (size_t i = 0; i < loomc_result_artifact_count(r); ++i) {
      const auto *artifact = loomc_result_artifact_at(r, i);
      if (std::string(artifact->format.data, artifact->format.size) !=
          LOOMC_ARTIFACT_FORMAT_CMD_PROGRAM_LISTING)
        continue;
      ++listing_count;
      loomc_byte_sequence_callback_t callback{};
      callback.fn = [](void *user, loomc_byte_span_t bytes) {
        static_cast<std::string *>(user)->append(
            reinterpret_cast<const char *>(bytes.data), bytes.data_length);
        return loomc_ok_status();
      };
      callback.user_data = &listing;
      ASSERT_TRUE(
          Ok(loomc_byte_sequence_enumerate(artifact->contents, callback)));
      if (directory) {
        const auto path = output / "command-program.listing";
        ASSERT_TRUE(Ok(loomc_artifact_write_to_path(
            artifact, loomc_make_cstring_view(path.c_str()),
            loomc_allocator_system())));
      }
    }
    ASSERT_EQ(listing_count, 1u);
    ASSERT_FALSE(listing.empty());
    if (counted_projection) {
      const std::regex dispatch(R"(cmd\.dispatch\.[^\n]+)");
      std::vector<std::string> dispatches;
      for (std::sregex_iterator it(listing.begin(), listing.end(), dispatch),
           end;
           it != end; ++it)
        dispatches.push_back(it->str());
      // The count producer runs after preparation and publishes separate
      // indirect grids for the wide product and the original fallback.
      ASSERT_EQ(dispatches.size(), 4u) << listing;
      EXPECT_NE(dispatches[0].find("cmd.dispatch.direct<"), std::string::npos);
      EXPECT_NE(dispatches[1].find("cmd.dispatch.direct.barrier<"),
                std::string::npos);
      const std::regex indirect(
          R"(cmd\.dispatch\.indirect\.dynamic\.barrier<[^>]+>\[([^\]]+)\])");
      std::smatch wide_grid, fallback_grid;
      ASSERT_TRUE(std::regex_search(dispatches[2], wide_grid, indirect))
          << listing;
      ASSERT_TRUE(std::regex_search(dispatches[3], fallback_grid, indirect))
          << listing;
      EXPECT_NE(wide_grid[1].str(), fallback_grid[1].str());
    }
    if (!expected_grid.empty()) {
      ASSERT_EQ(expected_grid.size(), 3u);
      // The public cmd-assembly diagnostic spells direct counts as references
      // to u32 constants. This bounded check does not decode command bytecode
      // or reconstruct an executable/benchmark from its diagnostic output.
      const std::regex constant(
          R"((%[A-Za-z0-9_.$]+) = cmd\.constant\.u32 ([0-9]+))");
      std::map<std::string, uint32_t> values;
      for (std::sregex_iterator it(listing.begin(), listing.end(), constant),
           end;
           it != end; ++it)
        values[(*it)[1]] = uint32_t(std::stoul((*it)[2]));
      const std::regex dispatch(
          R"(cmd\.dispatch\.direct(?:\.barrier)?<[^>]+>\[([^\]]+)\])");
      const std::regex any_dispatch(R"(cmd\.dispatch\.[^\n]+)");
      std::string last_dispatch;
      for (std::sregex_iterator
               it(listing.begin(), listing.end(), any_dispatch),
           end;
           it != end; ++it)
        last_dispatch = it->str();
      std::smatch direct;
      ASSERT_TRUE(std::regex_search(last_dispatch, direct, dispatch))
          << listing;
      std::istringstream grid(direct[1]);
      for (const auto expected : expected_grid) {
        std::string value;
        ASSERT_TRUE(bool(grid >> value)) << listing;
        if (value.back() == ',')
          value.pop_back();
        ASSERT_EQ(values.count(value), 1u) << value << '\n' << listing;
        EXPECT_EQ(values.at(value), expected);
      }
    }
    if (!compile)
      return;
    loomc_compiler_t *c = nullptr;
    ASSERT_TRUE(Ok(loomc_compiler_create(context.get(), nullptr,
                                         loomc_allocator_system(), &c)));
    Owner<loomc_compiler_t, loomc_compiler_release> compiler(
        c, loomc_compiler_release);
    for (size_t i = 0; i < requests.size(); ++i) {
      auto *source = loomc_request_source(requests[i].get());
      if (directory) {
        const auto bytes = loomc_source_contents(source);
        std::ofstream stream(output /
                                 ("request-" + std::to_string(i) + ".request"),
                             std::ios::binary);
        stream.write(reinterpret_cast<const char *>(bytes.data),
                     bytes.data_length);
      }
      loomc_module_t *m = nullptr;
      loomc_result_t *parsed = nullptr;
      ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
          context.get(), workspace.get(), source, nullptr,
          loomc_allocator_system(), &m, &parsed)));
      Module leaf(m, loomc_module_release);
      Owner<loomc_result_t, loomc_result_release> parse_result(
          parsed, loomc_result_release);
      ASSERT_TRUE(parsed && loomc_result_succeeded(parsed))
          << Diagnostics(parsed);
      if (directory) {
        std::ofstream stream(output /
                             ("request-" + std::to_string(i) + ".loom"));
        stream << Text(m);
      }
      loomc_compile_artifact_options_t artifact_options{};
      artifact_options.target_profile = p;
      loomc_result_t *compiled = nullptr;
      ASSERT_TRUE(Ok(loomc_compile_artifact(
          c, workspace.get(), nullptr, m, &artifact_options,
          loomc_allocator_system(), &compiled)));
      Owner<loomc_result_t, loomc_result_release> compiled_result(
          compiled, loomc_result_release);
      ASSERT_TRUE(compiled && loomc_result_succeeded(compiled))
          << Diagnostics(compiled);
      EXPECT_GT(loomc_result_artifact_count(compiled), 0u);
      if (directory)
        for (size_t j = 0; j < loomc_result_artifact_count(compiled); ++j) {
          const auto *a = loomc_result_artifact_at(compiled, j);
          const auto path = output / ("request-" + std::to_string(i) +
                                      "-artifact-" + std::to_string(j));
          ASSERT_TRUE(Ok(loomc_artifact_write_to_path(
              a, loomc_make_cstring_view(path.c_str()),
              loomc_allocator_system())));
        }
    }
  }
};
TEST_P(LinkedConfigTest, PreservesEncodingReferencesAboveUint16) {
  std::string source = "func.def @ordinary_values() {\n";
  for (uint32_t i = 0; i <= UINT16_MAX; ++i) {
    source += "  %v" + std::to_string(i) + " = index.constant 1 : index\n";
  }
  source += R"loom(
  func.return
}
func.def public @encoded_view(%storage: buffer, %width: index) -> (f32) {
  %zero = index.constant 0 : offset
  %layout = encoding.layout.strided [%width, 1] : encoding<layout>
  %view = buffer.view %storage[%zero] : buffer -> view<2x4xf32, %layout>
  %value = view.load %view[1, 2] : view<2x4xf32, %layout> -> f32
  func.return %value : f32
}
)loom";
  const auto path = SaveVariant(source, "large-scoped-encoding");
  ASSERT_FALSE(path.empty()) << parse_error;
  loomc_module_t *raw = nullptr;
  std::string error;
  ASSERT_TRUE(hrx::loom::ReadLinkProduct(context.get(), workspace.get(), path,
                                         &raw, &error, nullptr, nullptr))
      << error;
  Module reloaded(raw, loomc_module_release);
  const auto text = Text(reloaded.get());
  EXPECT_NE(text.find("view<2x4xf32, %layout>"), std::string::npos);
}

TEST_P(LinkedConfigTest, MatrixAllocationsAndActualRequests) {
  for (int rows : {1, 16, 17, 64, 65, 128, 129, 256, 257, 512}) {
    SCOPED_TRACE(rows);
    auto module = Link(MatrixRoot(rows), MatrixProducts());
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const auto padded = rows <= 16 ? rows : (rows + 63) / 64 * 64;
    // Actual first caller allocation uses the selected query, before dispatch.
    EXPECT_EQ(FirstAllocation(module.get()), padded * 256 * 4) << text;
    const bool counted = rows == 256;
    const std::regex wide(
        R"(kernel\.launch @llm\.platform\.regular_projection\.codec12_m128\[)");
    EXPECT_EQ(std::regex_search(text, wide), counted) << text;
    const std::vector<uint32_t> direct_grid =
        rows > 16 && !counted
            ? std::vector<uint32_t>{4u, uint32_t(padded / 64), 1u}
            : std::vector<uint32_t>{};
    Observe(module.get(), "matrix-t" + std::to_string(rows), rows == 17,
            direct_grid, "proof.root", true, counted);
  }
}
TEST_P(LinkedConfigTest, Q6DecodeRowsSelectsMeasuredCrossover) {
  const auto variant = DecodeRowsVariant();
  ASSERT_FALSE(variant.empty());
  auto module = Link(MatrixRoot(16, 4096, 9728, 14), MatrixProducts(variant));
  ASSERT_NE(module, nullptr);
  const auto text = Text(module.get());
  EXPECT_NE(text.find("kernel.launch @llm.platform.projection.q6k_k9728_t16["),
            std::string::npos)
      << text;
}
TEST_P(LinkedConfigTest, AttentionActualDenseAndSpanRequests) {
  for (int rows : {1, 17, 128})
    for (bool spans : {false, true}) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(spans);
      auto module = Link(AttentionRoot(rows, spans), AttentionProducts());
      ASSERT_NE(module, nullptr);
      Observe(module.get(),
              std::string(spans ? "span-t" : "dense-t") + std::to_string(rows),
              rows == 17, {uint32_t((rows + 15) / 16), 8u, 1u});
    }
}
TEST_P(LinkedConfigTest,
       NongatedWindowPrefillUsesBoundsAndRetainsNativePolicy) {
  struct Case {
    int rows, qh, kh, capacity, pool, window;
    bool bulk;
  };
  for (const auto c : {Case{17, 8, 1, 64, 128, 1024, true},
                       {32, 32, 4, 2048, 2112, 1024, true},
                       {32, 32, 4, 1152, 0, 0, true},
                       {32, 32, 4, 16, 64, 1024, false},
                       {16, 32, 4, 1152, 1152, 1024, false},
                       {1, 32, 4, 1152, 1152, 1024, false},
                       {32, 16, 4, 1152, 1152, 1024, false},
                       {32, 32, 4, 2048, 1984, 1024, false},
                       {32, 32, 4, 2048, 2111, 1024, false},
                       {512, 8, 1, 512, 512, 0, true},
                       {17, 128, 16, 64, 128, 1024, true}}) {
    for (bool selected : {false, true}) {
      auto source = H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool);
      const std::string before = "@llm.decoder.attend_h128";
      const std::string after = "@llm.attention.decode_window_rows";
      for (size_t pos = 0;
           (pos = source.find(before, pos)) != std::string::npos;
           pos += after.size())
        source.replace(pos, before.size(), after);
      auto replace = [&](const std::string &a, const std::string &b) {
        const auto pos = source.find(a);
        ASSERT_NE(pos, std::string::npos);
        source.replace(pos, a.size(), b);
      };
      replace("(%R:index", "(%H:index,%R:index");
      replace("%C:index,%P:index", "%C:index,%W:index,%P:index");
      replace("%R = index.constant",
              "%H=index.constant 128:index\n%W=index.constant " +
                  std::to_string(c.window) + ":index\n%R = index.constant");
      replace(">(%R,", ">(%H,%R,");
      replace("%layers,%C,%P", "%layers,%C,%W,%P");
      replace("):(index", "):(index,index,index");
      source =
          "func.def public pure @loomify.config.layer_window(%layer:index)->(index,index) { %W=index.constant " +
          std::to_string(c.window) + ":index\n%local=index.constant " +
          std::to_string(int(c.window != 0)) +
          ":index\nfunc.return %W,%local:index,index }\n" + source;
      std::vector<std::string> products{
          Fragment("lib/architectures/mellum", "implementation"),
          Product("lib/platforms/amdgpu/gfx11/targets.loombc")};
      if (selected) {
        products.push_back(Product(
            "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
        products.push_back(Fragment("lib/platforms/amdgpu/gfx11",
                                    "attention_h128_implementation"));
      }
      auto module = Link(source, products);
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk[") !=
              std::string::npos,
          selected && c.bulk);
      if (!(selected && c.rows == 1))
        EXPECT_NE(
            text.find("kernel.launch @llm.attention.window_rows_h128_plain["),
            std::string::npos);
      else
        EXPECT_NE(
            text.find(
                "kernel.launch @llm.platform.attention.native_window_partition_h128["),
            std::string::npos);
      if (selected && c.bulk)
        Observe(module.get(),
                "window-prefill-gqa8-r" + std::to_string(c.rows) + "-q" +
                    std::to_string(c.qh) + "-k" + std::to_string(c.kh) + "-c" +
                    std::to_string(c.capacity) + "-p" + std::to_string(c.pool) +
                    "-w" + std::to_string(c.window),
                false);
    }
  }
}

TEST_P(LinkedConfigTest, MellumPrefillPreservesActualWindowMapAndLatePool) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loomify_gguf::testing::mellum::Catalog(4), &descriptor, &error))
      << error;
  ConfigurationSettings settings{32, 1152};
  settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loomify_gguf::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/mellum", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("mellum", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.mellum_epoch"}, true, &raw, &error, nullptr, nullptr,
      facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("config.get @loomify.attention.pool_capacity"),
            std::string::npos);
  for (const char *pool : {"1152", "1216"}) {
    ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loomify.attention.pool_capacity", pool}}, &error))
        << error;
    loomc_module_t *copy = nullptr;
    ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                      loomc_allocator_system(), &copy)));
    Module bound(copy, loomc_module_release);
    loomc_config_binding_t binding{
        loomc_make_cstring_view("loomify.attention.pool_capacity"),
        loomc_make_cstring_view(pool)};
    loomc_module_config_options_t options{};
    options.config.bindings = &binding;
    options.config.binding_count = 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_result_t *configured = nullptr;
    ASSERT_TRUE(
        Ok(loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                     loomc_allocator_system(), &configured)));
    Owner<loomc_result_t, loomc_result_release> result(configured,
                                                       loomc_result_release);
    ASSERT_TRUE(configured && loomc_result_succeeded(configured))
        << Diagnostics(configured);
    Observe(bound.get(),
            "window-prefill-gqa8-actual-mellum-pool-" + std::string(pool),
            false, {}, "generated.mellum_epoch");
  }
}

TEST_P(LinkedConfigTest, MellumMixedCodecLargePrefillCompiles) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loomify_gguf::testing::mellum::Catalog(), &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {512, 2560}, &facts, &error))
      << error;
  facts.source += hrx::loomify_gguf::testing::StopFacts({});
  const auto *architecture = SelectArchitecture(descriptor.family);
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_TRUE(architecture && platform);
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkNumericalProducts(
      context.get(), workspace.get(), root.string(), facts.source,
      *architecture, *platform, &raw, &error, false, nullptr, nullptr, {}, 512))
      << error;
  Module module(raw, loomc_module_release);
  EXPECT_NE(
      Text(module.get())
          .find(
              "kernel.launch @llm.platform.experts.grouped_generic_swiglu_large["),
      std::string::npos);
  Observe(module.get(), "mellum-mixed-codec-prefill", true, {},
          "generated.mellum_epoch", false, false, platform->selector);
}

TEST_P(LinkedConfigTest,
       MellumNativeZeroGridMaterializesWithoutPositiveDispatch) {
  const std::string source = R"(
kernel.decl @llm.attention.window_rows_h128_plain(%R:index,%QH:index,%KH:index) launch(%KH:index, %layer:index, %layers:index, %C:index, %P:index, %scale:f32, %window: index, %cb:offset, %co:offset, %mo:offset, %epoch:buffer, %map:buffer, %q:buffer, %gate: buffer, %cache:buffer, %out:buffer)
command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {
 %zero=index.constant 0:index
 %one=index.constant 1:index
 %QH=index.constant 32:index
 %KH=index.constant 4:index
 %C=index.constant 64:index
 %scale=scalar.constant 0.088388346135616302:f32
 %cb=index.constant 16:offset
 %co=index.constant 12:offset
 %mo=index.constant 0:offset
 %W=index.constant 1024:index
 kernel.launch @llm.attention.window_rows_h128_plain[%zero,%QH,%KH](%KH, %zero, %one, %C, %zero, %scale, %W, %cb, %co, %mo, %epoch, %map, %q, %q, %cache, %out):[index, index, index](index, index, index, index, index, f32, index, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)
 command.return
}
)";
  auto module =
      Link(source, {Fragment("lib/architectures/mellum", "implementation"),
                    Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_NE(module, nullptr);
  Observe(module.get(), "mellum-native-zero", false, {32u, 0u, 1u});
}
TEST_P(LinkedConfigTest, GatedSingletonSelectionKeepsModelScalarPolicies) {
  for (const std::string family : {"lfm3", "laguna", "muse-glimmer"}) {
    const int kind = family == "lfm3" ? 0 : family == "laguna" ? 1 : 2;
    const int qh = kind == 0 ? 16 : kind == 1 ? 48 : 32;
    const int kh = kind == 0 ? 4 : kind == 1 ? 8 : 2;
    const int window = kind == 0 ? 256 : kind == 1 ? 512 : 2048;
    const std::string scalar =
        kind == 0   ? "llm.attention.window_rows_h128_sigmoid"
        : kind == 1 ? "llm.attention.window_rows_h128_softplus"
                    : "llm.attention.window_rows_h128_element";
    for (const int rows : {1, 17})
      for (const bool selected : {false, true}) {
        SCOPED_TRACE(family + "/" + std::to_string(rows) +
                     (selected ? "/selected" : "/default"));
        std::ostringstream source;
        source
            << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n";
        if (kind == 1)
          source
              << "func.def public pure inline @loomify.config.layer_info(%layer:index)->(index,index,index,index){ %qh=index.constant "
              << qh << ":index\n %width=index.constant " << qh * 128
              << ":index\n %W=index.constant " << window
              << ":index\n %local=index.constant 1:index\n func.return %qh,%width,%W,%local:index,index,index,index }\n";
        if (kind == 2)
          source
              << "func.def public pure inline @loomify.config.layer_window(%layer:index)->(index,index){ %W=index.constant "
              << window
              << ":index\n %local=index.constant 1:index\n func.return %W,%local:index,index }\n";
        source
            << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
            << "%kind=index.constant " << kind << ":index\n"
            << "%H=index.constant 128:index\n%rows=index.constant " << rows
            << ":index\n"
            << "%qh=index.constant " << qh << ":index\n%kh=index.constant "
            << kh << ":index\n"
            << "%layer=index.constant 1:index\n%layers=index.constant 2:index\n%C=index.constant 4096:index\n%P=index.constant 8192:index\n"
            << "%W=index.constant " << window
            << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 256:offset\n%co=index.constant 12:offset\n%mo=index.constant 2048:offset\n"
            << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
        std::vector<std::string> products{
            Fragment(("lib/architectures/" + family).c_str(), "implementation"),
            Product("lib/platforms/amdgpu/gfx11/targets.loombc")};
        if (selected) {
          products.push_back(Product(
              "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
          products.push_back(Fragment("lib/platforms/amdgpu/gfx11",
                                      "attention_h128_implementation"));
        }
        auto module = Link(source.str(), products);
        ASSERT_NE(module, nullptr);
        const auto text = Text(module.get());
        const bool native = selected && rows == 1;
        for (const std::string launch :
             {"llm.platform.attention.native_window_partition_h128",
              "llm.platform.attention.combine_decode_state",
              "llm.attention.decode_gate_h128"})
          EXPECT_EQ(text.find("kernel.launch @" + launch + "[") !=
                        std::string::npos,
                    native)
              << launch;
        EXPECT_EQ(text.find("kernel.launch @" + scalar + "[") !=
                      std::string::npos,
                  !native);
      }
  }
}

TEST_P(LinkedConfigTest, GatedPrefillSupportsLfm3LatePoolGlobalAndLocalPolicy) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loomify_gguf::testing::Lfm3Catalog(), &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ConfigurationSettings settings{128, 512};
  settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loomify_gguf::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/lfm3", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("lfm3", *platform))
    products.push_back(Product(provider));
  const std::string root = "generated.lfm3_epoch";
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products, {root.c_str()},
      true, &raw, &error, nullptr, nullptr, facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  const std::string bulk =
      "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_bulk[";
  const auto first = text.find(bulk);
  ASSERT_NE(first, std::string::npos);
  // This catalog has one global and one local attention layer. Each keeps
  // its own tiled evaluator; convolution and query/gate preparation stay
  // family-owned.
  EXPECT_EQ(text.find(bulk, first + bulk.size()), std::string::npos);
  const std::string local =
      "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_window_bulk[";
  const auto local_first = text.find(local);
  ASSERT_NE(local_first, std::string::npos);
  EXPECT_EQ(text.find(local, local_first + local.size()), std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.attention.window_rows_h128_sigmoid["),
            std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.convolution.shortconv7["),
            std::string::npos);
  EXPECT_NE(text.find("config.get @loomify.attention.pool_capacity"),
            std::string::npos);
  for (const char *pool : {"512", "576"}) {
    ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loomify.attention.pool_capacity", pool}}, &error))
        << error;
    loomc_module_t *copy = nullptr;
    ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                      loomc_allocator_system(), &copy)));
    Module bound(copy, loomc_module_release);
    loomc_config_binding_t binding{
        loomc_make_cstring_view("loomify.attention.pool_capacity"),
        loomc_make_cstring_view(pool)};
    loomc_module_config_options_t options{};
    options.config.bindings = &binding;
    options.config.binding_count = 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_result_t *configured = nullptr;
    ASSERT_TRUE(
        Ok(loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                     loomc_allocator_system(), &configured)));
    Owner<loomc_result_t, loomc_result_release> result(configured,
                                                       loomc_result_release);
    ASSERT_TRUE(configured && loomc_result_succeeded(configured))
        << Diagnostics(configured);
    Observe(bound.get(), std::string("gated-prefill-pool-") + pool, false, {},
            root);
  }
}

TEST_P(LinkedConfigTest, H128OperationSelectsGqa2AndKeepsRawAndGroupFallbacks) {
  const std::string generic = "kernel.launch @llm.decoder.attention_rows_h128[";
  const std::string wave =
      "kernel.launch @llm.platform.attention.h128_gqa2_rows[";
  const std::string paired =
      "kernel.launch @llm.platform.attention.h128_gqa2_rows_pair[";
  for (const int rows : {1, 2, 3, 63, 64, 127, 128, 512})
    for (const auto heads : {std::pair<int, int>{8, 8},
                             {16, 8},
                             {32, 8},
                             {28, 4},
                             {32, 4},
                             {2, 1},
                             {128, 64},
                             {65, 65}})
      for (const bool selected : {false, true}) {
        SCOPED_TRACE(std::to_string(rows) + "/" + std::to_string(heads.first) +
                     "/" + std::to_string(heads.second) +
                     (selected ? "/selected" : "/raw"));
        auto module = Link(H128Root(rows, heads.first, heads.second),
                           H128Products(selected));
        ASSERT_NE(module, nullptr);
        const auto text = Text(module.get());
        const bool gqa2 = selected && heads.first == 2 * heads.second;
        const bool gqa2_prefill = gqa2 && rows >= 17;
        const bool gqa2_donor = gqa2_prefill && rows % 16 == 0;
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.platform.attention.loomfun_flash2_h128_gqa2[") !=
                std::string::npos,
            gqa2_donor);
        const bool gqa1_prefill = selected && rows >= 17 &&
                                  heads.first == heads.second &&
                                  heads.second <= 64;
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa1_precise_bulk[") !=
                std::string::npos,
            gqa1_prefill);
        const bool gqa4_prefill = selected && rows >= 17 &&
                                  heads.first == 4 * heads.second &&
                                  heads.first <= 128 && heads.second <= 32;
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_precise_bulk[") !=
                std::string::npos,
            gqa4_prefill);
        const bool gqa7_or_8_prefill = selected && rows >= 17 &&
                                       (heads.first == 7 * heads.second ||
                                        heads.first == 8 * heads.second);
        const bool shared_flash2 = (gqa4_prefill || gqa7_or_8_prefill) &&
                                   rows >= 64 && rows % 16 == 0 &&
                                   heads.second >= 4 && heads.second <= 8;
        const bool residual_flash2 =
            (gqa1_prefill || (gqa4_prefill && !shared_flash2)) && rows >= 64 &&
            rows % 16 == 0;
        for (const int ratio : {4, 7, 8}) {
          const std::string flash2 =
              "kernel.launch @llm.platform.attention.flash2_h128_gqa" +
              std::to_string(ratio) + "[";
          EXPECT_EQ(text.find(flash2) != std::string::npos,
                    shared_flash2 && heads.first == ratio * heads.second);
        }
        for (const int ratio : {1, 4}) {
          const auto kernel =
              "kernel.launch @llm.platform.attention.flash2_h128_residual_gqa" +
              std::to_string(ratio) + "[";
          EXPECT_EQ(text.find(kernel) != std::string::npos,
                    residual_flash2 && heads.first == ratio * heads.second);
        }
        // The canonical decode product owns non-GQA2 singleton fallback.
        const bool native_singleton = selected && rows == 1 && !gqa2;
        const std::string native =
            "kernel.launch @llm.platform.attention.native_partition_h128[";
        const std::string native_combine =
            "kernel.launch @llm.platform.attention.combine_decode_state[";
        EXPECT_NE(
            text.find(native_singleton
                          ? native
                          : (gqa2 ? (rows > 1 ? paired : wave) : generic)),
            std::string::npos);
        EXPECT_EQ(text.find(gqa2 || native_singleton ? generic : wave),
                  std::string::npos);
        EXPECT_EQ(text.find(native) != std::string::npos, native_singleton);
        EXPECT_EQ(text.find(native_combine) != std::string::npos,
                  native_singleton);
        EXPECT_EQ(text.find(paired) != std::string::npos, gqa2 && rows > 1);
        if (gqa2 && rows > 1)
          EXPECT_EQ(text.find(wave), std::string::npos);
        const auto launch = text.find("kernel.launch @");
        ASSERT_NE(launch, std::string::npos);
        const bool context_split =
            gqa2 && rows == 1 && heads.first == 16 && heads.second == 8;
        const auto partial =
            text.find("kernel.launch @llm.attention.split_context_h128[");
        const auto combine =
            text.find("kernel.launch @llm.attention.combine_context_h128[");
        const auto adaptive_partial = text.find(
            "kernel.launch @llm.attention.split_context_h128_adaptive[");
        const auto adaptive_combine = text.find(
            "kernel.launch @llm.attention.combine_context_h128_adaptive[");
        EXPECT_EQ(partial, std::string::npos);
        EXPECT_EQ(combine, std::string::npos);
        EXPECT_EQ(adaptive_partial != std::string::npos, context_split);
        EXPECT_EQ(adaptive_combine != std::string::npos, context_split);
        size_t count = 0;
        for (size_t pos = 0;
             (pos = text.find("kernel.launch @", pos)) != std::string::npos;
             ++pos)
          ++count;
        EXPECT_EQ(count,
                  context_split || gqa2_donor || shared_flash2 ||
                          residual_flash2
                      ? 3u
                      : (native_singleton || gqa1_prefill || gqa2_prefill ||
                                 gqa4_prefill || gqa7_or_8_prefill
                             ? 2u
                             : 1u));
      }
}
TEST_P(LinkedConfigTest, NonstandardH128ScaleUsesResidentContinuationTiles) {
  for (const auto geometry : {std::pair<int, int>{1023, 1024},
                              {1024, 960},
                              {1024, 1024},
                              {2560, 2560}}) {
    const auto [capacity, pool] = geometry;
    const auto module =
        Link(H128Root(512, 32, 8, capacity, pool, false, "0.0078125"),
             H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch "
                        "@llm.platform.attention.flash2_h128_residual_gqa4[") !=
                  std::string::npos,
              capacity >= 1024 && pool >= capacity);
    EXPECT_EQ(text.find("kernel.launch "
                        "@llm.platform.attention.flash2_h128_gqa4["),
              std::string::npos);
  }
}
TEST_P(LinkedConfigTest,
       OrdinaryGqa6PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 12, 2, 512, 512, true},
                       {127, 12, 2, 512, 512, true},
                       {1, 12, 2, 512, 512, false},
                       {128, 24, 4, 512, 512, true},
                       {128, 12, 2, 1024, 1024, true},
                       {128, 12, 2, 512, 0, true},
                       {128, 12, 2, 512, 8192, true},
                       {128, 12, 2, 512, 576, true},
                       {128, 12, 2, 512, 448, false},
                       {128, 12, 2, 512, 575, false},
                       {128, 16, 8, 512, 512, false},
                       {17, 126, 21, 64, 128, true},
                       {32, 12, 2, 17, 64, true},
                       {32, 12, 2, 16, 64, false},
                       {16, 12, 2, 512, 512, false},
                       {64, 12, 2, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa6-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H128Root(128, 12, 2, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
}
TEST_P(LinkedConfigTest,
       OrdinaryGqa8PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 8, 1, 65, 128, true},
                       {32, 32, 4, 512, 576, true},
                       {128, 16, 2, 512, 0, true},
                       {512, 8, 1, 512, 512, true},
                       {17, 128, 16, 64, 128, true},
                       {32, 32, 4, 17, 64, true},
                       {32, 32, 4, 16, 64, false},
                       {16, 32, 4, 512, 576, false},
                       {1, 32, 4, 512, 576, false},
                       {32, 32, 4, 512, 448, false},
                       {32, 32, 4, 512, 575, false},
                       // G8 remains absent; G7 has its own selection proof.
                       {32, 28, 4, 512, 576, false},
                       {17, 8, 1, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa8-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H128Root(128, 32, 4, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
  Link(H128Root(513, 32, 4, 1024, 1024), H128Products(true), false,
       "llm.decoder.attend_h128");
  Link(H128Root(32, 129, 16, 512, 576), H128Products(true), false,
       "llm.decoder.attend_h128");
}
TEST_P(LinkedConfigTest,
       OrdinaryGqa7H64PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 14, 2, 512, 512, true},
                       {127, 14, 2, 512, 512, true},
                       {1, 14, 2, 512, 512, false},
                       {128, 24, 4, 512, 512, false},
                       {128, 14, 2, 1024, 1024, true},
                       {128, 14, 2, 512, 0, true},
                       {128, 14, 2, 512, 8192, true},
                       {128, 14, 2, 512, 576, true},
                       {128, 14, 2, 512, 448, false},
                       {128, 14, 2, 512, 575, false},
                       {128, 16, 8, 512, 512, false},
                       {17, 126, 18, 64, 128, true},
                       {32, 14, 2, 17, 64, true},
                       {32, 14, 2, 16, 64, false},
                       {16, 14, 2, 512, 512, false},
                       {64, 14, 2, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H64Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa7_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(
          text.find("kernel.launch @llm.decoder.attention_rows_h64_or_empty["),
          std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa7-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H64Root(128, 14, 2, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa7_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h64["),
            std::string::npos);
}
TEST_P(LinkedConfigTest, H64HybridPrefillForwardingTerminatesAcrossItsDomain) {
  struct Case {
    int rows, qh, kh, capacity, pool, group;
  };
  for (const auto c : {
           Case{32, 32, 8, 512, 576, 4},
           {17, 128, 32, 64, 128, 4},
           {512, 4, 1, 512, 0, 4},
           {32, 14, 2, 512, 576, 7},
           {17, 126, 18, 64, 128, 7},
           {32, 24, 8, 512, 576, 0},
           {32, 64, 8, 512, 576, 0},
           {32, 32, 8, 16, 64, 0},
           {32, 32, 8, 17, 64, 4},
           {32, 32, 8, 512, 448, 0},
           {32, 32, 8, 512, 575, 0},
           {16, 32, 8, 512, 512, 0},
           {1, 32, 8, 512, 512, 0},
           {32, 128, 64, 512, 512, 0},
       })
    for (bool forward : {false, true})
      for (bool selected : {false, true}) {
        SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                     std::to_string(c.kh) + "/" + std::to_string(c.capacity) +
                     "/" + std::to_string(c.pool) +
                     (forward ? "/forward" : "/direct") +
                     (selected ? "/selected" : "/raw"));
        auto module =
            Link(H64Root(c.rows, c.qh, c.kh, c.capacity, c.pool, forward),
                 H128Products(selected));
        ASSERT_NE(module, nullptr);
        const auto text = Text(module.get());
        for (int group : {4, 7})
          EXPECT_EQ(
              text.find(
                  "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa" +
                  std::to_string(group) + "_precise_bulk[") !=
                  std::string::npos,
              selected && c.group == group);
        if (selected && c.group)
          Observe(module.get(),
                  "ordinary-prefill-gqa" + std::to_string(c.group) + "-h64-r" +
                      std::to_string(c.rows) + "-qh" + std::to_string(c.qh) +
                      "-kh" + std::to_string(c.kh) + "-c" +
                      std::to_string(c.capacity) + "-p" +
                      std::to_string(c.pool) +
                      (forward ? "-forward" : "-direct"),
                  false);
      }
}
TEST_P(LinkedConfigTest, OrdinaryGqa2PrefillRetainsPairedFallbackAndRawScope) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 16, 8, 512, 512, true},
                       {127, 16, 8, 512, 512, true},
                       {1, 16, 8, 512, 512, false},
                       {128, 32, 16, 512, 512, true},
                       {128, 16, 8, 1024, 1024, true},
                       {128, 16, 8, 512, 0, true},
                       {128, 16, 8, 512, 8192, true},
                       {128, 16, 8, 512, 576, true},
                       {128, 16, 8, 512, 448, false},
                       {128, 16, 8, 512, 575, false},
                       {17, 128, 64, 64, 128, true},
                       {32, 16, 8, 17, 64, true},
                       {32, 16, 8, 16, 64, false},
                       {16, 16, 8, 512, 512, false},
                       {64, 16, 8, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa2_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.h128_gqa2_rows_pair[") !=
            std::string::npos,
        c.rows > 1);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_precise_bulk["),
        std::string::npos);
    if (c.bulk)
      Observe(module.get(),
              "ordinary-prefill-gqa2-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
  }
  auto raw = Link(H128Root(128, 16, 8, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa2_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
}
TEST_P(LinkedConfigTest,
       OrdinaryGqa4PrefillUsesStructuralBoundsAndOldFallbacks) {
  struct Case {
    int rows, qh, kh, capacity, pool, group;
    bool paired;
  };
  for (const auto c : {
           Case{17, 4, 1, 65, 128, 4, false},
           {32, 32, 8, 63, 64, 4, false},
           {128, 4, 1, 65, 128, 4, false},
           {64, 16, 4, 512, 512, 4, false},
           {64, 20, 5, 1024, 1088, 4, false},
           {128, 16, 4, 512, 0, 4, false},
           {128, 16, 4, 512, 576, 4, false},
           {512, 4, 1, 512, 512, 4, false},
           {17, 128, 32, 128, 192, 4, false},
           {17, 4, 1, 4096, 4224, 4, false},
           {17, 4, 1, 262144, 0, 4, false},
           {128, 28, 7, 2048, 4194304, 4, false},
           {17, 4, 1, 1, 0, 0, false},
           {16, 16, 4, 512, 512, 0, false},
           {1, 16, 4, 512, 512, 0, false},
           {128, 16, 4, 512, 448, 0, false},
           {128, 16, 4, 512, 575, 0, false},
           {128, 32, 4, 512, 512, 8, false},
           {17, 18, 9, 128, 192, 2, true},
           {128, 16, 8, 512, 512, 2, true},
           {128, 16, 8, 512, 448, 0, true},
           {128, 12, 2, 512, 512, 6, false},
           {17, 128, 64, 64, 128, 2, true},
           {17, 126, 21, 64, 128, 6, false},
           {32, 4, 1, 17, 64, 4, false},
           {32, 4, 1, 16, 64, 0, false},
           {32, 8, 8, 512, 512, 0, false},
           {32, 24, 8, 512, 512, 0, false},
       }) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    for (const int group : {2, 4, 6, 8})
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa" +
              std::to_string(group) + "_precise_bulk[") != std::string::npos,
          c.group == group);
    if (c.paired)
      EXPECT_NE(
          text.find(
              "kernel.launch @llm.platform.attention.h128_gqa2_rows_pair["),
          std::string::npos);
    if (c.group != 0)
      Observe(module.get(),
              "ordinary-prefill-gqa" + std::to_string(c.group) + "-r" +
                  std::to_string(c.rows) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-p" + std::to_string(c.pool),
              false);
  }
  auto raw = Link(H128Root(128, 16, 4, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  EXPECT_EQ(
      Text(raw.get()).find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_precise_bulk["),
      std::string::npos);
  EXPECT_NE(
      Text(raw.get()).find("kernel.launch @llm.decoder.attention_rows_h128["),
      std::string::npos);
}
TEST_P(LinkedConfigTest, OrdinaryGroupedPrefillRetainsCheckedLatePoolRoutes) {
  const auto qwen2 =
      hrx::loomify_gguf::testing::qwen2::ModelFacts(1536, 1, 8960);
  const auto qwen3 = hrx::loomify_gguf::testing::Qwen3ModelFacts(1024, 1);
  const auto qwen2_g8 =
      hrx::loomify_gguf::testing::qwen2::ModelFacts(2048, 1, 8960);
  hrx::model::ModelDescriptor qwen64;
  std::string fixture_error;
  ASSERT_TRUE(Qwen2H64Facts(&qwen64, &fixture_error)) << fixture_error;
  hrx::model::ModelDescriptor smollm3;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::SmolLm3Catalog(1), &smollm3, &fixture_error))
      << fixture_error;
  for (const auto &route :
       {std::make_pair(qwen2, "6"), std::make_pair(qwen3, "2"),
        std::make_pair(qwen64, "7"), std::make_pair(smollm3, "4"),
        std::make_pair(qwen2_g8, "8")}) {
    const auto &descriptor = route.first;
    for (const uint64_t capacity : {512u, 4096u}) {
      ConfigurationFacts facts;
      ConfigurationSettings settings{128, capacity};
      settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
      std::string error;
      ASSERT_TRUE(
          DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
          << error;
      facts.source += hrx::loomify_gguf::testing::StopFacts({});
      const auto root = "generated." + descriptor.family + "_epoch";
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      std::vector<std::string> products{
          Fragment(("lib/architectures/" + descriptor.family).c_str(),
                   "implementation"),
          Product(platform->targets)};
      for (const auto *provider :
           SelectArchitectureProducts(descriptor.family, *platform))
        products.push_back(Product(provider));
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source, products,
          {root.c_str()}, true, &raw, &error, nullptr, nullptr,
          facts.runtime_pool_defaults))
          << error;
      Module module(raw, loomc_module_release);
      const auto text = Text(module.get());
      const std::string group = route.second;
      const std::string bulk = "flash_prefill_h" +
                               std::string(group == "7" ? "64" : "128") +
                               "_gqa" + group + "_precise_bulk";
      EXPECT_NE(
          text.find("kernel.launch @llm.platform.attention." + bulk + "["),
          std::string::npos);
      EXPECT_NE(text.find("config.get @loomify.attention.pool_capacity"),
                std::string::npos);
      for (const auto &pool :
           {std::to_string(capacity), std::to_string(capacity + 64)}) {
        ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
            context.get(), workspace.get(), module.get(),
            {{"loomify.attention.pool_capacity", pool}}, &error))
            << error;
        loomc_module_t *copy = nullptr;
        ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                          loomc_allocator_system(), &copy)));
        Module bound(copy, loomc_module_release);
        loomc_config_binding_t binding{
            loomc_make_cstring_view("loomify.attention.pool_capacity"),
            loomc_make_cstring_view(pool.c_str())};
        loomc_module_config_options_t options{};
        options.config.bindings = &binding;
        options.config.binding_count = 1;
        options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
        loomc_result_t *configured = nullptr;
        ASSERT_TRUE(Ok(
            loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                      loomc_allocator_system(), &configured)));
        Owner<loomc_result_t, loomc_result_release> configured_result(
            configured, loomc_result_release);
        ASSERT_TRUE(configured && loomc_result_succeeded(configured))
            << Diagnostics(configured);
        Observe(bound.get(),
                "ordinary-prefill-gqa" + group + "-c" +
                    std::to_string(capacity) + "-pool-" + pool,
                false, {}, root);
      }
    }
  }
}
TEST_P(LinkedConfigTest, H128SplitCapacityGateUsesBoundedAdaptiveScratch) {
  for (const int capacity :
       {127, 128, 129, 255, 256, 257, 511, 512, 513, 1353, 1354, 2047, 2048}) {
    SCOPED_TRACE(capacity);
    auto module = Link(H128Root(1, 16, 8, capacity), H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.attention.split_context_h128["),
              std::string::npos);
    EXPECT_EQ(text.find("kernel.launch @llm.attention.combine_context_h128["),
              std::string::npos);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.attention.split_context_h128_adaptive[") !=
            std::string::npos,
        capacity >= 128);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.attention.combine_context_h128_adaptive[") !=
            std::string::npos,
        capacity >= 128);
    EXPECT_EQ(text.find("buffer.alloca<global>") != std::string::npos,
              capacity >= 128);
    if (capacity >= 128) {
      const int parts = std::max(8, std::min(64, (capacity + 31) / 32));
      EXPECT_EQ(FirstAllocation(module.get()), 16 * parts * 130 * 4);
    }
  }
}
TEST_P(LinkedConfigTest, H128SelectedProductRequiresItsConcreteBody) {
  auto products = H128Products(false);
  const auto adapter =
      SaveVariant(Read(root / "lib/programs/decoder/attention_gqa2.loom"),
                  "h128-adapter-only");
  ASSERT_FALSE(adapter.empty());
  products.push_back(adapter);
  Link(H128Root(128, 16, 8), products, false,
       "llm.platform.attention.h128_gqa2_rows");
  // Strict native LINK validates the selected product declarations even when
  // this geometry would use its generic branch. A partial product is invalid;
  // raw consumers omit it altogether and retain the tested default above.
  Link(H128Root(128, 32, 8), products, false,
       "llm.platform.attention.h128_gqa2_rows");
}
TEST_P(LinkedConfigTest, H128SelectedProductRequiresContextSplitBodies) {
  auto products = H128Products(false);
  products.push_back(Product("lib/programs/decoder/attention_gqa2.loom"));
  products.push_back(
      Product("lib/platforms/amdgpu/gfx11/attention_h128_rows.loom"));
  Link(H128Root(1, 16, 8), products, false, "llm.attention.");
}
TEST_P(LinkedConfigTest, H128SelectedProductRequiresAdaptiveBodies) {
  const auto adapter = Read(root / "lib/programs/decoder/attention_gqa2.loom");
  for (const std::string name :
       {"split_context_h128_adaptive", "combine_context_h128_adaptive"}) {
    SCOPED_TRACE(name);
    auto text = Read(Product(
        "lib/platforms/amdgpu/gfx11/attention_h128_implementation_text.loom"));
    const std::string symbol = "@llm.attention." + name;
    const auto definition = text.find("kernel.def " + symbol + "(");
    ASSERT_NE(definition, std::string::npos);
    text.insert(definition + std::string("kernel.def ").size() + symbol.size(),
                "_absent");
    const auto declaration = adapter.find("kernel.decl " + symbol + "(");
    ASSERT_NE(declaration, std::string::npos);
    const auto end = adapter.find('\n', declaration);
    ASSERT_NE(end, std::string::npos);
    text = adapter.substr(declaration, end - declaration + 1) + text;
    auto products = H128Products(false);
    const auto variant = SaveVariant(text, "h128-missing-" + name);
    ASSERT_FALSE(variant.empty());
    products.push_back(variant);
    Link(H128Root(1, 16, 8), products, false, symbol.c_str());
  }
}
TEST_P(LinkedConfigTest, ProductionPlatformProductsRejectEmptyAndDuplicates) {
  const auto *arch = SelectArchitecture("qwen3");
  const auto *actual_platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(arch, nullptr);
  ASSERT_NE(actual_platform, nullptr);
  ASSERT_EQ(actual_platform->products.size(), 7u);
  auto expect_failure = [&](const PlatformProfile &platform,
                            const char *message) {
    loomc_module_t *out = nullptr;
    std::string error;
    EXPECT_FALSE(LinkNumericalProducts(context.get(), workspace.get(),
                                       root.string(), "", *arch, platform, &out,
                                       &error));
    EXPECT_EQ(out, nullptr);
    EXPECT_NE(error.find(message), std::string::npos) << error;
  };
  auto platform = *actual_platform;
  platform.products.push_back(platform.products.back());
  expect_failure(platform, "duplicate platform product");
  platform = *actual_platform;
  platform.products.push_back(nullptr);
  expect_failure(platform, "empty platform product");
  platform = *actual_platform;
  platform.mma_product = nullptr;
  expect_failure(platform, "platform MMA ABI and provider product disagree");
  platform = *actual_platform;
  platform.isa.mma = MmaAbi::kNone;
  expect_failure(platform, "platform MMA ABI and provider product disagree");
  platform = *actual_platform;
  platform.isa.mma = MmaAbi::kWmmaGfx12;
  expect_failure(platform, "platform MMA ABI has no matching provider product");
}
TEST_P(LinkedConfigTest, ActualQwen3CallersAllocateAndPreparePaddedRows) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(hrx::loomify_gguf::testing::Qwen3ModelFacts(),
                                  "fixture", {17, 128}, &facts, &error))
      << error;
  for (const bool ffn : {false, true}) {
    const auto name =
        std::string("validated.qwen3.") + (ffn ? "ffn0" : "attention0");
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Product("lib/architectures/qwen3/layer_fixture.loombc"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {name.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    ASSERT_NE(module, nullptr);
    Observe(module.get(), ffn ? "qwen3-ffn-t17" : "qwen3-qkv-t17", false, {},
            name);
  }
}
TEST_P(LinkedConfigTest, EveryOrdinaryBucketResolvesTheModelEntrypoint) {
  for (const char *family :
       {"inkling2_loop", "smollm3", "gemma4",       "gpt-oss", "minicpm3",
        "qwen2vl",       "qwen3vl", "muse-glimmer", "flint",   "mellum",
        "laguna",        "phi3",    "lfm2",         "lfm2moe", "spark2_5",
        "lfm3",          "qwen2",   "mistral3",     "qwen3",   "qwen3moe",
        "llama",         "gemma3"}) {
    SCOPED_TRACE(family);
    const auto *assembly = SelectArchitecture(family);
    ASSERT_NE(assembly, nullptr);
    ASSERT_EQ(assembly->roots.size(), 10u);
    const auto path = Fragment(
        (std::string("lib/architectures/") + family).c_str(), "implementation");
    loomc_module_t *raw = nullptr;
    loomc_result_t *diagnostics = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context.get(), workspace.get(), loomc_make_cstring_view(path.c_str()),
        nullptr, loomc_allocator_system(), &raw, &diagnostics)));
    Owner<loomc_result_t, loomc_result_release> parsed(diagnostics,
                                                       loomc_result_release);
    ASSERT_TRUE(diagnostics && loomc_result_succeeded(diagnostics))
        << Diagnostics(diagnostics);
    Module module(raw, loomc_module_release);
    loomc_module_interop_view_t view{};
    loomc_result_t *converted = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module.get(), loomc_allocator_system(), &view, &converted)));
    Owner<loomc_result_t, loomc_result_release> inspected(converted,
                                                          loomc_result_release);
    ASSERT_TRUE(converted && loomc_result_succeeded(converted))
        << Diagnostics(converted);
    std::map<std::string, const loom_op_t *> definitions;
    for (size_t i = 0; i < view.module->symbols.count; ++i) {
      const auto &symbol = view.module->symbols.entries[i];
      const auto name =
          loom_string_table_get(&view.module->strings, symbol.name_id);
      if (symbol.defining_op)
        definitions.emplace(std::string(name.data, name.size),
                            symbol.defining_op);
    }
    // Each configured ordinary closure chooses one attention and FFN body.
    // Aliases and routed/sink consumers must not pull in a second dense body.
    const std::set<std::string> shared_decoder_families = {
        "qwen2",   "qwen3",    "mistral3", "qwen2vl",
        "qwen3vl", "qwen3moe", "flint",    "gpt-oss"};
    if (shared_decoder_families.count(family)) {
      for (const std::string role : {"layer", "attention", "ffn"}) {
        const auto shared = "loomify.decoder." + role;
        ASSERT_TRUE(definitions.count(shared)) << shared;
        ASSERT_TRUE(loom_command_def_isa(definitions.at(shared))) << shared;
        EXPECT_EQ(loom_command_def_specialization_count(definitions.at(shared)),
                  role == "ffn" ? 3u : 4u)
            << shared;
        for (const std::string prefix : {"qwen2", "qwen3", "mistral3"})
          EXPECT_EQ(definitions.count("loomify." + prefix + "." + role), 0u);
      }
    }
    const std::string owner = "loomify.model.execute";
    ASSERT_TRUE(definitions.count(owner)) << owner;
    ASSERT_TRUE(loom_command_def_isa(definitions.at(owner)));
    EXPECT_EQ(loom_command_def_specialization_count(definitions.at(owner)), 1);
    for (size_t i = 2, rows = 2; i < assembly->roots.size(); ++i, rows *= 2) {
      const auto root_name = std::string("generated.") + family + "_t" +
                             std::to_string(rows) + "_epoch";
      EXPECT_EQ(assembly->roots[i], root_name);
      ASSERT_TRUE(definitions.count(root_name)) << root_name;
      const auto *root = definitions.at(root_name);
      ASSERT_TRUE(loom_command_def_isa(root));
      size_t calls = 0;
      const auto *body = loom_command_def_body(root);
      for (size_t b = 0; b < body->block_count; ++b)
        for (const auto *op = body->blocks[b]->first_op; op; op = op->next_op)
          if (loom_command_launch_isa(op)) {
            const auto callee = loom_command_launch_callee(op).symbol_id;
            const auto name = loom_string_table_get(
                &view.module->strings,
                view.module->symbols.entries[callee].name_id);
            EXPECT_EQ(std::string(name.data, name.size), owner);
            EXPECT_EQ(loom_command_launch_specializations(op).count, 1u);
            EXPECT_EQ(loom_command_launch_bindings(op).count, 7u);
            ++calls;
          }
      EXPECT_EQ(calls, 1u);
    }
  }
}

TEST_P(LinkedConfigTest,
       CanonicalDescriptorsMaterializeNonDefaultShapesAndFormats) {
  for (const std::string family : {"qwen3", "mistral3", "qwen2vl", "qwen3vl"}) {
    const bool mistral = family == "mistral3";
    for (const uint32_t tag : {12u, 13u}) {
      SCOPED_TRACE(family);
      SCOPED_TRACE(tag);
      auto descriptor = hrx::loomify_gguf::testing::Qwen3ModelFacts(
          2048, mistral ? 4 : 5, true, 16, mistral ? 8 : 4, 8192);
      if (family == "qwen2vl")
        descriptor =
            hrx::loomify_gguf::testing::qwen2::ModelFacts(1536, 2, 8192);
      descriptor.family = family;
      if (family == "qwen2vl" || family == "qwen3vl") {
        descriptor.vision_language.emplace();
        descriptor.vision_language->rope_sections = {16, 16, 16, 16};
        descriptor.vision_language->interleaved_rope = family == "qwen3vl";
      }
      if (mistral) {
        descriptor.rope.scaling_kind = "yarn";
        descriptor.rope.scaling_factor = 16;
        descriptor.rope.original_context = 16384;
        descriptor.rope.yarn_low = 10;
        descriptor.rope.yarn_high = 41;
        descriptor.attention_temperature_scale = .1f;
        for (auto &layer : descriptor.layers)
          layer.tensors.erase(std::remove_if(layer.tensors.begin(),
                                             layer.tensors.end(),
                                             [](const auto &b) {
                                               return b.role == "query_norm" ||
                                                      b.role == "key_norm";
                                             }),
                              layer.tensors.end());
      }
      for (auto &layer : descriptor.layers)
        for (auto &binding : layer.tensors)
          if (binding.tensor.rank == 2) {
            auto &t = binding.tensor;
            t.storage_type = tag;
            ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
                tag, t.normalized_extents[0], t.normalized_extents[1],
                &t.byte_size));
          }
      if (mistral) {
        // Prove the actual global embedding/output routes, not only layer tags.
        for (auto &binding : descriptor.globals)
          if (binding.tensor.rank == 2) {
            auto &tensor = binding.tensor;
            tensor.storage_type = tag;
            ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
                tag, tensor.normalized_extents[0], tensor.normalized_extents[1],
                &tensor.byte_size));
          }
        // Direct resolved descriptors have a separate native index boundary
        // from the logical reader's metadata ceiling.
        if (tag == 13)
          descriptor.rope.original_context = uint64_t(INT64_MAX);
      }
      ConfigurationFacts facts;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "nondefault", {17, 513},
                                      &facts, &error))
          << error;
      EXPECT_NE(
          facts.source.find("@loomify.serving.token_capacity = 17 : index"),
          std::string::npos);
      EXPECT_EQ(facts.source.find("@loomify.model.prefill_token_count"),
                std::string::npos);
      facts.source += hrx::loomify_gguf::testing::StopFacts({2, 4});
      const auto root = "generated." + descriptor.family + "_epoch";
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      std::vector<std::string> products{
          Fragment(("lib/architectures/" + descriptor.family).c_str(),
                   "implementation"),
          Product(platform->targets)};
      for (const auto *provider :
           SelectArchitectureProducts(descriptor.family, *platform))
        products.push_back(Product(provider));
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source, products,
          {root.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      EXPECT_NE(module, nullptr);
    }
  }
}

TEST_P(LinkedConfigTest, OrdinarySingletonSelectsOneRowProjectionRequests) {
  for (const bool q1 : {false, true}) {
    auto descriptor = hrx::loomify_gguf::testing::Qwen3ModelFacts();
    if (q1) {
      auto retag = [](auto &bindings) {
        for (auto &binding : bindings) {
          auto &tensor = binding.tensor;
          if (tensor.rank != 2)
            continue;
          tensor.storage_type = 41;
          ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
              41, tensor.normalized_extents[0], tensor.normalized_extents[1],
              &tensor.byte_size));
        }
      };
      retag(descriptor.globals);
      for (auto &layer : descriptor.layers)
        retag(layer.tensors);
    }
    for (const uint32_t capacity : {1u, 8u, 128u, 512u}) {
      SCOPED_TRACE(capacity);
      SCOPED_TRACE(q1);
      ConfigurationFacts facts;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {capacity, 1024},
                                      &facts, &error))
          << error;
      EXPECT_EQ(facts.specialized_decode, capacity > 1);
      facts.source += hrx::loomify_gguf::testing::StopFacts({151643, 151645});
      const std::string root = capacity == 1 ? "generated.qwen3_epoch"
                                             : "generated.qwen3_decode_epoch";
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source,
          {Fragment("lib/architectures/qwen3", "implementation"),
           Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
           Product(
               "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
          {root.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      Observe(module.get(),
              "ordinary-singleton-" + std::to_string(capacity) +
                  (q1 ? "-q1" : "-q4q6"),
              false, {}, root);
    }
  }
}

TEST_P(LinkedConfigTest, OrdinaryShapesSelectActualExecutionRowsAndPolicy) {
  struct Shape {
    uint32_t capacity, bucket, rows;
    bool full_profile = true;
  };
  for (const auto &shape : std::vector<Shape>{{1, 256, 1},
                                              {17, 32, 17},
                                              {128, 2, 2},
                                              {128, 4, 4},
                                              {128, 8, 8},
                                              {128, 16, 16},
                                              {128, 32, 32},
                                              {128, 128, 128},
                                              {129, 256, 129},
                                              {512, 256, 256},
                                              {128, 2, 2, false}}) {
    SCOPED_TRACE(::testing::Message() << shape.capacity << "/" << shape.bucket);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(
        shape.full_profile ? hrx::loomify_gguf::testing::Qwen3ShapeModelFacts()
                           : hrx::loomify_gguf::testing::Qwen3ModelFacts(2560),
        "fixture", {shape.capacity, 1024}, &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({151643, 151645});
    const auto root =
        "generated.qwen3_t" + std::to_string(shape.bucket) + "_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/qwen3", "implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    CheckExecutionRows(module.get(), shape.rows);
    Observe(module.get(),
            std::string(shape.rows <= 16 ? "ordinary-small-shape-"
                                         : "ordinary-shape-") +
                std::to_string(shape.capacity) + "-" +
                std::to_string(shape.bucket),
            false, {}, root);
  }
}

TEST_P(LinkedConfigTest, LlamaAndGemmaBucketsReduceActualEmbeddingRows) {
  for (const auto &descriptor :
       {hrx::loomify_gguf::testing::LlamaModelFacts(),
        hrx::loomify_gguf::testing::gemma3::ModelFacts()}) {
    for (uint32_t rows : {2u, 4u, 16u, 64u}) {
      SCOPED_TRACE(descriptor.family);
      SCOPED_TRACE(rows);
      ConfigurationFacts facts;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {128, 1024},
                                      &facts, &error))
          << error;
      facts.source += hrx::loomify_gguf::testing::StopFacts({});
      const auto root = "generated." + descriptor.family + "_t" +
                        std::to_string(rows) + "_epoch";
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      std::vector<std::string> products{
          Fragment(("lib/architectures/" + descriptor.family).c_str(),
                   "implementation"),
          Product(platform->targets)};
      for (const auto *provider :
           SelectArchitectureProducts(descriptor.family, *platform))
        products.push_back(Product(provider));
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source, products,
          {root.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      CheckExecutionRows(module.get(), rows);
    }
  }
}

// Actual generated model roots; synthetic admitted model facts, not checkpoint
// fidelity.
TEST_P(LinkedConfigTest, LlamaPrefillPreservesFreshPrecisionAndFallback) {
  struct Case {
    int rows, phase, capacity, heads;
    bool bulk;
    int width = 128;
    bool flash2 = false;
  };
  for (const auto c : {Case{17, 0, 1024, 24, true},
                       {32, 0, 512, 24, true},
                       {128, 0, 8192, 24, true},
                       {16, 0, 512, 24, false},
                       {32, 1, 512, 24, false},
                       {1, 0, 4096, 24, false},
                       {1, 0, 2560, 32, false},
                       {32, 0, 512, 32, true},
                       {64, 0, 1024, 32, true, 128, true},
                       {65, 0, 1024, 32, true},
                       {512, 0, 2560, 32, true, 128, true},
                       {512, 0, 4096, 32, true, 128, true},
                       {32, 0, 512, 16, false},
                       {17, 0, 512, 32, true, 64},
                       {16, 0, 512, 32, false, 64},
                       {32, 1, 512, 32, false, 64}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.phase) + "/" +
                 std::to_string(c.capacity) + "/" + std::to_string(c.heads) +
                 "/h" + std::to_string(c.width));
    auto descriptor = hrx::loomify_gguf::testing::LlamaModelFacts(
        c.heads * c.width, 128256, 8192, 1, c.heads);
    if (c.width == 64) {
      descriptor.key_head_width = descriptor.value_head_width = c.width;
      descriptor.rope.width = c.width;
      uint64_t offset = 4096;
      std::map<std::string, hrx::model::TensorRecord> tensors;
      auto resize = [&](hrx::model::TensorBinding &binding) {
        auto &tensor = binding.tensor;
        if (auto found = tensors.find(tensor.name); found != tensors.end()) {
          tensor = found->second;
          return;
        }
        if (binding.role == "rope_frequencies")
          tensor.normalized_extents[0] = c.width / 2;
        if (binding.role == "key" || binding.role == "value")
          tensor.normalized_extents[1] = 8 * c.width;
        ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0],
            tensor.rank == 2 ? tensor.normalized_extents[1] : 1,
            &tensor.byte_size));
        tensor.absolute_offset = offset;
        offset += (tensor.byte_size + 255) / 256 * 256;
        tensors.emplace(tensor.name, tensor);
      };
      for (auto &binding : descriptor.globals)
        resize(binding);
      for (auto &layer : descriptor.layers)
        for (auto &binding : layer.tensors)
          resize(binding);
    }
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture",
                                    {uint64_t(c.rows), uint64_t(c.capacity)},
                                    &facts, &error))
        << error;
    std::ostringstream source;
    source
        << facts.source << hrx::loomify_gguf::testing::StopFacts({})
        << "template.decl @loomify.llama.attend_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cb:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer)\n"
        << "command.def public @proof.root() launch(%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer){\n"
        << "%rows=index.constant " << c.rows << ":index\n%phase=index.constant "
        << c.phase
        << ":index\n%layer=index.constant 0:index\n%co=index.constant 12:offset\n%cb=index.constant 64:offset\n%mo=index.constant 16:offset\n"
        << "template.apply<@loomify.llama.attend_rows>(%layer,%phase,%rows,%co,%cb,%mo,%control,%map,%query,%cache,%out):(index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
    const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment("lib/architectures/llama", "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts("llama", *platform))
      products.push_back(Product(provider));
    auto module = Link(source.str(), products);
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const auto leaf = "flash_prefill_h" + std::to_string(c.width) +
                      (c.heads == 24 ? "_gqa3" : "_gqa4") + "_precise_bulk";
    const std::regex call(
        std::string(R"(kernel\.launch @llm\.platform\.attention\.)") + leaf +
        R"(\[[^\n]*?\]\([^,]+, [^,]+, (%[^, ]+),)");
    std::smatch match;
    EXPECT_EQ(std::regex_search(text, match, call), c.bulk);
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.attention.flash2_h128_gqa4[") !=
            std::string::npos,
        c.flash2);
    if (c.bulk) {
      ASSERT_EQ(match.size(), 2u);
      EXPECT_NE(text.find(match[1].str() + " = index.constant 256 : index"),
                std::string::npos);
    }
    Observe(module.get(),
            "llama-general-r" + std::to_string(c.rows) + "-phase" +
                std::to_string(c.phase) + "-c" + std::to_string(c.capacity) +
                "-qh" + std::to_string(c.heads) + "-h" +
                std::to_string(c.width),
            false);
  }
}

TEST_P(LinkedConfigTest, SharedSingletonSelectionPreservesLlamaPolicy) {
  auto catalog = hrx::loomify_gguf::testing::qwen2::Catalog(1536, 1, 8960);
  for (auto &metadata : catalog.metadata)
    if (metadata.key == "qwen2.attention.head_count")
      metadata.scalar = uint64_t{24};
  uint64_t offset = 4096;
  for (auto &tensor : catalog.tensors) {
    if (tensor.name.find("attn_k.") != std::string::npos ||
        tensor.name.find("attn_v.") != std::string::npos)
      tensor.normalized_extents[tensor.rank == 2 ? 1 : 0] = 128;
    ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
        tensor.storage_type, tensor.normalized_extents[0],
        tensor.rank == 2 ? tensor.normalized_extents[1] : 1,
        &tensor.byte_size));
    tensor.absolute_offset = offset;
    offset += (tensor.byte_size + 31) / 32 * 32;
  }
  hrx::model::ModelDescriptor qwen;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &qwen, &error)) << error;
  auto alias = hrx::loomify_gguf::testing::qwen2::ModelFacts(1536, 1, 8960);
  alias.family = "qwen2vl";
  alias.vision_language.emplace();
  alias.vision_language->rope_sections = {16, 16, 16, 16};
  alias.vision_language->interleaved_rope = false;
  auto llama =
      hrx::loomify_gguf::testing::LlamaModelFacts(3072, 128256, 8192, 1, 24);
  auto qwen128 = hrx::loomify_gguf::testing::qwen2::ModelFacts(1536, 1, 8960);
  for (const auto &descriptor : {qwen, alias, qwen128, llama}) {
    for (const bool singleton : {true, false}) {
      SCOPED_TRACE(descriptor.family);
      SCOPED_TRACE(singleton);
      ConfigurationFacts facts;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {17, 4096}, &facts,
                                      &error))
          << error;
      facts.source += hrx::loomify_gguf::testing::StopFacts({});
      const auto root_name = "generated." + descriptor.family +
                             (singleton ? "_decode_epoch" : "_epoch");
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      std::vector<std::string> products{
          Fragment(("lib/architectures/" + descriptor.family).c_str(),
                   "implementation"),
          Product(platform->targets)};
      for (const auto *provider :
           SelectArchitectureProducts(descriptor.family, *platform))
        products.push_back(Product(provider));
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source, products,
          {root_name.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      const auto text = Text(module.get());
      const bool expected = singleton && descriptor.family == "llama";
      EXPECT_EQ(
          text.find("kernel.launch @llm.platform.attention.decode_state[") !=
              std::string::npos,
          expected);
      const bool native = singleton && descriptor.family != "llama";
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.combine_decode_state[") !=
              std::string::npos,
          native);
      EXPECT_EQ(text.find("kernel.launch @llm.platform.attention."
                          "combine_decode_state_grouped[") != std::string::npos,
                expected);
      EXPECT_EQ(
          text.find("kernel.launch @llm.rmsnorm.pack_q8_1_x4_singleton[") !=
              std::string::npos,
          expected);
      const bool h64 =
          descriptor.family == "qwen2" &&
          descriptor.embedding_width / descriptor.layers.front().query_heads ==
              64;
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.native_partition_h64[") !=
              std::string::npos,
          native && h64);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.native_partition_h128[") !=
              std::string::npos,
          native && !h64);
      if (descriptor.family != "llama")
        EXPECT_EQ(
            text.find(
                h64 ? "kernel.launch @llm.decoder.attention_rows_h64["
                    : "kernel.launch @llm.decoder.attention_rows_h128[") !=
                std::string::npos,
            !singleton);
      CheckExecutionRows(module.get(), singleton ? 1 : 17);
      if (expected)
        Observe(module.get(), "nongated-" + descriptor.family + "-decode",
                false, {}, root_name);
    }
  }
}

// Match the qualified checkpoint geometry without claiming synthetic weights
// reproduce its answers. F16 keeps the non-block-aligned hidden width admitted.
TEST_P(LinkedConfigTest, NativeSingletonUsesStructuralCapacityAndPool) {
  hrx::model::ModelDescriptor qwen;
  std::string error;
  ASSERT_TRUE(Qwen2H64Facts(&qwen, &error)) << error;
  // The maintained VL contract admits H128; do not invent H64 M-RoPE support.
  auto alias = hrx::loomify_gguf::testing::qwen2::ModelFacts(1536, 1, 8960);
  alias.family = "qwen2vl";
  alias.vision_language.emplace();
  alias.vision_language->rope_sections = {16, 16, 16, 16};
  alias.vision_language->interleaved_rope = false;
  struct Route {
    bool vision;
    bool singleton;
    uint32_t context;
    uint32_t pool;
    bool late = false;
  };
  for (const auto &route : std::array<Route, 6>{{
           {false, true, 4096, 4096},
           {false, false, 4096, 4096},
           {false, true, 8192, 8192},
           {false, true, 4096, 8192},
           {true, true, 4096, 4096},
           {false, true, 4096, 4096, true},
       }}) {
    const auto &descriptor = route.vision ? alias : qwen;
    SCOPED_TRACE(descriptor.family);
    SCOPED_TRACE(route.singleton);
    SCOPED_TRACE(route.context);
    SCOPED_TRACE(route.pool);
    ConfigurationFacts facts;
    ConfigurationSettings settings{17, route.context};
    if (route.late)
      settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
        << error;
    if (route.pool != route.context) {
      const std::string key = "@loomify.attention.pool_capacity = 4096 : index";
      const auto at = facts.source.find(key);
      ASSERT_NE(at, std::string::npos);
      facts.source.replace(at, key.size(),
                           "@loomify.attention.pool_capacity = 8192 : index");
    }
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    const auto root = "generated." + descriptor.family +
                      (route.singleton ? "_decode_epoch" : "_epoch");
    const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment(("lib/architectures/" + descriptor.family).c_str(),
                 "implementation"),
        Product(platform->targets)};
    for (const auto *provider :
         SelectArchitectureProducts(descriptor.family, *platform))
      products.push_back(Product(provider));
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products, {root.c_str()},
        true, &raw, &error, nullptr, nullptr, facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const bool selected = !route.vision && route.singleton;
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.native_partition_h64[") !=
            std::string::npos,
        selected);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.native_partition_h128[") !=
            std::string::npos,
        route.vision && route.singleton);
    if (!route.vision)
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.decoder.attention_rows_h64_or_empty[") !=
              std::string::npos,
          !selected);
    if (route.late) {
      EXPECT_NE(text.find("config.get @loomify.attention.pool_capacity"),
                std::string::npos);
      for (const char *pool : {"4096", "8192"}) {
        ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
            context.get(), workspace.get(), module.get(),
            {{"loomify.attention.pool_capacity", pool}}, &error))
            << error;
        loomc_module_t *copy = nullptr;
        ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                          loomc_allocator_system(), &copy)));
        Module bound(copy, loomc_module_release);
        loomc_config_binding_t binding{
            loomc_make_cstring_view("loomify.attention.pool_capacity"),
            loomc_make_cstring_view(pool)};
        loomc_module_config_options_t options{};
        options.config.bindings = &binding;
        options.config.binding_count = 1;
        options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
        loomc_result_t *configured = nullptr;
        ASSERT_TRUE(Ok(
            loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                      loomc_allocator_system(), &configured)));
        Owner<loomc_result_t, loomc_result_release> configured_result(
            configured, loomc_result_release);
        ASSERT_TRUE(configured && loomc_result_succeeded(configured))
            << Diagnostics(configured);
        Observe(bound.get(), std::string("qwen2-native-h64-pool-") + pool, true,
                {}, root);
      }
    }
    CheckExecutionRows(module.get(), route.singleton ? 1 : 17);
    if (selected && !route.late)
      Observe(module.get(), "qwen2-native-h64-decode", true, {}, root);
  }
}

TEST_P(LinkedConfigTest, InklingModelMaterializesNestedMmaProviders) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::Inkling2Catalog(), &descriptor, &error))
      << error;
  for (const uint32_t rows : {17u, 128u, 512u}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {rows, 4096}, &facts,
                                    &error))
        << error;
    facts.source +=
        "\nconfig.def @loomify.publication.raw_first = 200006 : i32\n"
        "config.def @loomify.publication.terminal_id = 200006 : i32\n";
    const std::string root_name = "generated.inkling2_loop_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root_name.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("template.apply"), std::string::npos);
    EXPECT_NE(text.find("llm.platform.experts.compressed_mma"),
              std::string::npos);
    Observe(module.get(), "inkling-t" + std::to_string(rows), false, {},
            root_name);
  }
}

TEST_P(LinkedConfigTest, InklingServingPoolRemainsLateForBothStageRoots) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::Inkling2Catalog(), &descriptor, &error))
      << error;
  ConfigurationSettings settings{128, 4096};
  settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  EXPECT_EQ(facts.runtime_pool_defaults,
            (hrx::loom::LateConfiguration{
                {"loomify.attention.pool_capacity", "4096"}}));
  facts.source +=
      "\nconfig.def @loomify.publication.raw_first = 200006 : i32\n"
      "config.def @loomify.publication.terminal_id = 200006 : i32\n";
  for (const char *name : {"generated.inkling2_loop_epoch",
                           "generated.inkling2_loop_decode_epoch"}) {
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {name}, true, &raw, &error, nullptr, nullptr,
        facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    EXPECT_NE(
        Text(module.get()).find("config.get @loomify.attention.pool_capacity"),
        std::string::npos);
    for (const auto *capacity : {"4096", "74880"})
      ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
          context.get(), workspace.get(), module.get(),
          {{"loomify.attention.pool_capacity", capacity}}, &error))
          << error;
  }
}

TEST_P(LinkedConfigTest, InklingDecodeRootMaterializesDirectExperts) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::Inkling2Catalog(), &descriptor, &error))
      << error;
  for (const uint32_t rows : {1u, 17u, 128u, 512u}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {rows, 4096}, &facts,
                                    &error))
        << error;
    EXPECT_EQ(facts.specialized_decode, rows > 1);
    facts.source +=
        "\nconfig.def @loomify.publication.raw_first = 200006 : i32\n"
        "config.def @loomify.publication.terminal_id = 200006 : i32\n";
    const std::string root_name = rows == 1
                                      ? "generated.inkling2_loop_epoch"
                                      : "generated.inkling2_loop_decode_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root_name.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    EXPECT_EQ(Text(module.get()).find("template.apply"), std::string::npos);
    Observe(module.get(), "inkling-direct-decode-t" + std::to_string(rows),
            false, {}, root_name);
  }
}

TEST_P(LinkedConfigTest,
       InklingVocabularyAndCodecVariantsMaterializeBothRoots) {
  for (const auto V : {256u, 1025u, 262144u}) {
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(
        hrx::model::testing::Inkling2Catalog(V - 1, V, V == 1025 ? 24 : 0),
        &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "variant", {17, 512}, &facts, &error))
        << error;
    facts.source += "config.def @loomify.publication.raw_first = 1 : i32\n"
                    "config.def @loomify.publication.terminal_id = 1 : i32\n";
    for (const char *root : {"generated.inkling2_loop_epoch",
                             "generated.inkling2_loop_decode_epoch"}) {
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source,
          {Fragment("lib/architectures/inkling2_loop", "implementation"),
           Fragment("lib/platforms/amdgpu/gfx11/experts",
                    "inkling2_implementation"),
           Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
           Product(
               "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
          {root}, true, &raw, &error))
          << V << ": " << error;
      Module module(raw, loomc_module_release);
      EXPECT_EQ(Text(module.get()).find("template.apply"), std::string::npos);
      Observe(module.get(), "inkling-v" + std::to_string(V), false, {}, root);
    }
  }
}

TEST_P(LinkedConfigTest, InklingRawEpsilonDoesNotChangeSelectedNormalization) {
  std::string baseline;
  for (const auto epsilon : {1e-6, 1e-3, 1e-12}) {
    auto catalog = hrx::model::testing::Inkling2Catalog();
    for (auto &field : catalog.metadata)
      if (field.key == "inkling2_loop.attention.layer_norm_rms_epsilon")
        field.scalar = epsilon;
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ASSERT_DOUBLE_EQ(descriptor.rms_epsilon, epsilon);
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {17, 512}, &facts, &error))
        << error;
    facts.source +=
        "config.def @loomify.publication.raw_first = 200006 : i32\n"
        "config.def @loomify.publication.terminal_id = 200006 : i32\n";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {"generated.inkling2_loop_epoch",
         "generated.inkling2_loop_decode_epoch"},
        true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_NE(text.find("llm.decoder.rmsnorm_active"), std::string::npos);
    EXPECT_NE(text.find("llm.decoder.output_norm_last"), std::string::npos);
    if (epsilon == 1e-6)
      baseline = text;
    EXPECT_TRUE(text == baseline)
        << "raw epsilon must not alter any selected operand";
    Observe(module.get(), "inkling-epsilon-" + std::to_string(epsilon), false,
            {}, "generated.inkling2_loop_epoch");
  }
}

TEST_P(LinkedConfigTest, MatrixAlignmentComesFromSelectedProduct) {
  const auto config =
      std::string("config.def @") + kAlignment + " = 128 : index\n";
  const auto variant = MatrixVariant(config);
  ASSERT_FALSE(variant.empty()) << parse_error;
  auto module = Link(MatrixRoot(17), MatrixProducts(variant));
  ASSERT_NE(module, nullptr);
  const auto text = Text(module.get());
  EXPECT_EQ(FirstAllocation(module.get()), 131072) << text;
  Observe(module.get(), "matrix-t17-overaligned", true, {4u, 2u, 1u});
}
TEST_P(LinkedConfigTest, MissingAndInvalidMatrixDefinitionsFail) {
  for (const auto &definition :
       {std::string(),
        std::string("config.def @") + kAlignment + " = 0 : index\n",
        std::string("config.def @") + kAlignment + " = -1 : index\n",
        std::string("config.def @") + kAlignment + " = 513 : index\n",
        std::string("config.def @") + kAlignment + " = 32 : index\n",
        std::string("config.def @") + kAlignment + " = 64.0 : f32\n"}) {
    SCOPED_TRACE(definition);
    const auto variant = MatrixVariant(definition);
    if (!variant.empty()) {
      Link(MatrixRoot(17), MatrixProducts(variant), false);
    } else {
      EXPECT_NE(parse_error.find("llm.platform."), std::string::npos)
          << parse_error;
    }
  }
}
TEST_P(LinkedConfigTest, SelectedMatrixOutputContractIsRequired) {
  constexpr auto *contract =
      "llm.platform.projection.scaled_f16.output_contract";
  // Actual selected leaves still provide a working control after relocation.
  ASSERT_NE(Link(MatrixRoot(17), MatrixProducts()), nullptr);
  for (const auto &definition :
       {std::string(),
        std::string(
            "template.def<@llm.platform.projection.scaled_f16.output_contract> "
            "@llm_gfx11_scaled_f16_output_contract(%rows:index,%columns:index) "
            "where [eq(%rows, 0)] { template.return }\n")}) {
    SCOPED_TRACE(definition);
    const auto variant = MatrixContractVariant(definition);
    ASSERT_FALSE(variant.empty()) << parse_error;
    Link(MatrixRoot(17), MatrixProducts(variant), false, contract);
  }
}
TEST_P(LinkedConfigTest, SelectedMatrixTileLegalityRemainsStrict) {
  // Encoded extents are independently correct for each width. Generic
  // preparation accepting 32 rows does not make the selected leaf legal.
  for (const int columns : {64, 256}) {
    auto module = Link(MatrixRoot(17, columns), MatrixProducts());
    ASSERT_NE(module, nullptr);
    EXPECT_EQ(FirstAllocation(module.get()), 64 * columns * 4);
    Observe(module.get(), "matrix-t17-n" + std::to_string(columns), false,
            {uint32_t(columns / 64), 1u, 1u});
  }
  const auto row_variant = MatrixVariant(std::string("config.def @") +
                                         kAlignment + " = 32 : index\n");
  ASSERT_FALSE(row_variant.empty()) << parse_error;
  Link(MatrixRoot(17), MatrixProducts(row_variant), false);
  Link(MatrixRoot(17, 32), MatrixProducts(), false);
}
TEST_P(LinkedConfigTest, MixedQkvMatrixFallbackSharesOnlyCanonicalPackets) {
  for (const int rows : {1, 17}) {
    SCOPED_TRACE(rows);
    auto module =
        Link(MatrixCompositionRoot(rows, false, true), MatrixProducts());
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const std::string pack =
        "kernel.launch @ggml_quantize_q8_1_x4_counted_f32[";
    const auto first = text.find(pack);
    ASSERT_NE(first, std::string::npos);
    EXPECT_EQ(text.find(pack, first + pack.size()), std::string::npos);
    EXPECT_EQ(text.find("kernel.launch @llm.projection.prepare_scaled_f16[") !=
                  std::string::npos,
              rows == 17);
    Observe(module.get(), "mixed-qkv-t" + std::to_string(rows), false);
  }
}
TEST_P(LinkedConfigTest, SmolLm3SplitQ8DecodeCompiles) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::SmolLm3Catalog(), &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {512, 2560}, &facts, &error))
      << error;
  facts.source += hrx::loomify_gguf::testing::StopFacts({});
  const auto *architecture = SelectArchitecture(descriptor.family);
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_TRUE(architecture && platform);
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkNumericalProducts(
      context.get(), workspace.get(), root.string(), facts.source,
      *architecture, *platform, &raw, &error, false, nullptr, nullptr, {}, 512))
      << error;
  Module module(raw, loomc_module_release);
  EXPECT_NE(
      Text(module.get())
          .find("kernel.launch @llm.platform.projection.split_q8_gate_up["),
      std::string::npos);
  Observe(module.get(), "smollm3-split-q8-decode", true, {},
          "generated.smollm3_decode_epoch", false, false, platform->selector);
}

TEST_P(LinkedConfigTest, SharedMatrixRouteBoundaryPreservesPreparationReuse) {
  for (const bool gated : {false, true})
    for (const int rows : {16, 17}) {
      SCOPED_TRACE(gated);
      SCOPED_TRACE(rows);
      auto products = MatrixProducts();
      if (gated) {
        products.push_back(Fragment("lib/programs/ffn", "gate_up"));
        products.push_back(Fragment("lib/programs/ffn", "matrix_gate_up"));
      }
      auto module = Link(MatrixCompositionRoot(rows, gated), products);
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const auto count = [&](const std::string &needle) {
        size_t result = 0;
        for (size_t pos = 0;
             (pos = text.find(needle, pos)) != std::string::npos;
             pos += needle.size())
          ++result;
        return result;
      };
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_scaled_f16["),
                rows == 17 ? 1u : 0u);
      EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_counted_f32["),
                rows == 16 && !gated ? 1u : 0u);
      EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_f32["), 0u);
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_f32_prefix["), 0u);
      EXPECT_EQ(
          count("kernel.launch @llm.platform.projection.pack_split_q8_pair["),
          rows == 16 && gated ? 1u : 0u);
      EXPECT_EQ(
          count("kernel.launch @llm.platform.projection.split_q8_gate_up["),
          rows == 16 && gated ? 1u : 0u);
      EXPECT_EQ(
          count("kernel.launch @llm.platform.regular_projection.codec12["),
          rows == 17 && !gated ? 3u : 0u);
      EXPECT_EQ(count("kernel.launch @llm.platform.q4k_scaled_f16_swiglu["),
                0u);
      EXPECT_EQ(count("kernel.launch @llm.platform.paired_projection["),
                rows == 17 && gated ? 1u : 0u);
      Observe(module.get(),
              std::string(gated ? "gated-t" : "qkv-t") + std::to_string(rows),
              false);
    }
}
TEST_P(LinkedConfigTest, BulkQkvPreservesQ8PolicyAndSelectsBlockedRows) {
  for (const int profile : {0, 1})
    for (const int rows : {1, 16, 17, 64, 128}) {
      SCOPED_TRACE(profile);
      SCOPED_TRACE(rows);
      auto source = MatrixCompositionRoot(rows, false);
      const auto replace = [&](const std::string &from, const std::string &to) {
        for (size_t position = 0;
             (position = source.find(from, position)) != std::string::npos;
             position += to.size())
          source.replace(position, from.size(), to);
      };
      replace("@llm.projection.matrix_qkv", "@llm.projection.policy_qkv");
      replace("(%T:index,%K:index", "(%P:index,%T:index,%K:index");
      replace("(%T,%K,%N,%N", "(%P,%T,%K,%N,%N");
      replace(
          "):(index,index,index,index,index,index,index,index,index,index,buffer",
          "):(index,index,index,index,index,index,index,index,index,index,index,buffer");
      replace("%T = index.constant", "%P = index.constant " +
                                         std::to_string(profile) +
                                         " : index\n%T = index.constant");
      auto module = Link(source, MatrixProducts());
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const auto count = [&](const std::string &needle) {
        size_t result = 0;
        for (size_t position = 0;
             (position = text.find(needle, position)) != std::string::npos;
             position += needle.size())
          ++result;
        return result;
      };
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_scaled_f16["), 0u);
      EXPECT_EQ(count("kernel.launch @llm.projection.q8_bulk_p" +
                      std::to_string(profile) + "_q12["),
                rows > 16 ? 3u : 0u);
      Observe(module.get(),
              "q8-bulk-qkv-p" + std::to_string(profile) + "-t" +
                  std::to_string(rows),
              false);
    }
}
TEST_P(LinkedConfigTest, MissingAndInconsistentAttentionDefinitionsFail) {
  const auto current =
      Read(root / "lib/platforms/amdgpu/gfx11/attention_h256_config.loom");
  const auto valid = AttentionVariant(current);
  ASSERT_FALSE(valid.empty());
  ASSERT_NE(Link(AttentionRoot(17, true), AttentionProducts(valid)), nullptr);
  std::vector<std::string> variants{std::string()};
  for (const auto &pair :
       {std::pair<std::string, std::string>{"= 16 :", "= 32 :"},
        {"= 256 :", "= 128 :"},
        {"= 16 :", "= 0 :"}}) {
    auto text = current;
    const auto at = text.find(pair.first);
    ASSERT_NE(at, std::string::npos);
    text.replace(at, pair.first.size(), pair.second);
    variants.push_back(text);
  }
  for (const auto &text : variants) {
    SCOPED_TRACE(text);
    const auto variant = AttentionVariant(text);
    if (!variant.empty()) {
      Link(AttentionRoot(17, true), AttentionProducts(variant), false);
    } else {
      EXPECT_NE(parse_error.find("llm.platform."), std::string::npos)
          << parse_error;
    }
  }
}
TEST_P(LinkedConfigTest, ConflictingDefinitionFailsNativeLink) {
  const auto source = MatrixRoot(17) + std::string("config.def @") +
                      kAlignment + " = 128 : index\n";
  loomc_module_t *raw = nullptr;
  std::string error;
  const auto success = LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), source, MatrixProducts(), {"proof.root"},
      true, &raw, &error);
  Module module(raw, loomc_module_release);
  EXPECT_FALSE(success);
  EXPECT_EQ(raw, nullptr);
  EXPECT_NE(error.find(kAlignment), std::string::npos) << error;
  EXPECT_NE(error.find("incompatible contract field 'value'"),
            std::string::npos)
      << error;
}
TEST_P(LinkedConfigTest, CanonicalSharedRootNeedsNoMatrixOrAttentionFacts) {
  auto source = MatrixRoot(1);
  source.resize(
      source.find("func.decl pure @llm.projection.matrix_output_rows"));
  source +=
      "template.decl @llm.projection.pack_input(%policy:index,%rows:index,%capacity:index,%K:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer)\n"
      "command.def public @proof.root() launch(%count:buffer,%input:buffer,%output:buffer) {\n"
      "%one = index.constant 1 : index\n%zero = index.constant 0 : index\n"
      "%K = index.constant 256 : index\n%origin = index.constant 0 : offset\n"
      "%dynamic = scalar.constant -1 : i32\n"
      "template.apply<@llm.projection.pack_input>(%one,%one,%one,%K,%zero,%dynamic,%origin,%count,%input,%output):(index,index,index,index,index,i32,offset,buffer,buffer,buffer)\n"
      "command.return\n}\n";
  auto module =
      Link(source, {Fragment("lib/programs/projection", "packed"),
                    Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_NE(module, nullptr);
  Observe(module.get(), "sparse-canonical", false);
}
TEST_P(LinkedConfigTest, ProviderAndModuleSerializationParity) {
  for (const bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    format_override = bytecode;
    auto module = Link(MatrixRoot(17), MatrixProducts());
    ASSERT_NE(module, nullptr);
    EXPECT_EQ(FirstAllocation(module.get()), 64 * 256 * 4);
    Observe(module.get(), "format-parity", true, {4u, 1u, 1u}, "proof.root",
            false);

    auto products = H128Products(false);
    auto adapter =
        SaveVariant(Read(root / "lib/programs/decoder/attention_gqa2.loom"),
                    "format-parity-incomplete-provider");
    ASSERT_FALSE(adapter.empty());
    products.push_back(adapter);
    Link(H128Root(128, 16, 8), products, false,
         "llm.platform.attention.h128_gqa2_rows");
  }
}

std::vector<bool> LinkedConfigFormats() {
  // Both full arms produce the existing external SOURCE/BC proof layout.
  if (std::getenv("LOOMIFY_LINKED_CONFIG_PROOF_DIR") ||
      std::getenv("LOOMIFY_LINKED_CONFIG_BASELINE"))
    return {false, true};
  return {true};
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
TEST(ArchitectureRegistry, GatedDeltaRetainsCustomHostManagedStateBoundary) {
  for (const char *family : {"qwen35", "qwen35moe"}) {
    const auto *entry = SelectArchitecture(family);
    ASSERT_NE(entry, nullptr);
    ASSERT_EQ(entry->roots.size(), 10u);
    EXPECT_STREQ(entry->roots[0], "generated.qwen_epoch");
    EXPECT_STREQ(entry->roots[1], "generated.qwen_decode_epoch");
    for (size_t i = 0, rows = 2; i < 8; ++i, rows *= 2) {
      const auto expected =
          "generated.qwen_t" + std::to_string(rows) + "_epoch";
      EXPECT_STREQ(entry->roots[i + 2], expected.c_str());
    }
    EXPECT_STREQ(entry->decode_root, entry->roots[1]);
    EXPECT_EQ(entry->publication_layout, PublicationLayout::kHostManaged);
    ASSERT_EQ(entry->runtime_pool_keys.size(), 1u);
    EXPECT_STREQ(entry->runtime_pool_keys[0],
                 "loomify.attention.pool_capacity");
  }
}
} // namespace

TEST_P(LinkedConfigTest, LagunaPrefillPreservesActualWindowMapAndLatePool) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loomify_gguf::testing::laguna::Catalog(5), &descriptor, &error))
      << error;
  ConfigurationSettings settings{32, 1024};
  settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loomify_gguf::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/laguna", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("laguna", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.laguna_epoch"}, true, &raw, &error, nullptr, nullptr,
      facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_softplus_window_bulk["),
      std::string::npos);
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_softplus_window_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("config.get @loomify.attention.pool_capacity"),
            std::string::npos);
  for (const char *pool : {"1024", "1088"}) {
    ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loomify.attention.pool_capacity", pool}}, &error))
        << error;
    loomc_module_t *copy = nullptr;
    ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                      loomc_allocator_system(), &copy)));
    Module bound(copy, loomc_module_release);
    loomc_config_binding_t binding{
        loomc_make_cstring_view("loomify.attention.pool_capacity"),
        loomc_make_cstring_view(pool)};
    loomc_module_config_options_t options{};
    options.config.bindings = &binding;
    options.config.binding_count = 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_result_t *configured = nullptr;
    ASSERT_TRUE(
        Ok(loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                     loomc_allocator_system(), &configured)));
    Owner<loomc_result_t, loomc_result_release> result(configured,
                                                       loomc_result_release);
    ASSERT_TRUE(configured && loomc_result_succeeded(configured))
        << Diagnostics(configured);
    Observe(bound.get(),
            "softplus-prefill-actual-laguna-pool-" + std::string(pool), false,
            {}, "generated.laguna_epoch");
  }
}

TEST_P(LinkedConfigTest,
       LagunaNativeZeroGridMaterializesWithoutPositiveDispatch) {
  const std::string source = R"(
kernel.decl @llm.attention.window_rows_h128_softplus(%R:index,%QH:index,%KH:index) launch(%KH:index, %layer:index, %layers:index, %C:index, %P:index, %scale:f32, %window: index, %cb:offset, %co:offset, %mo:offset, %epoch:buffer, %map:buffer, %q:buffer, %gate:buffer, %cache:buffer, %out:buffer)
command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer) {
 %zero=index.constant 0:index
 %one=index.constant 1:index
 %QH=index.constant 64:index
 %KH=index.constant 8:index
 %C=index.constant 64:index
 %scale=scalar.constant 0.088388346135616302:f32
 %cb=index.constant 16:offset
 %co=index.constant 12:offset
 %mo=index.constant 0:offset
 %W=index.constant 512:index
 kernel.launch @llm.attention.window_rows_h128_softplus[%zero,%QH,%KH](%KH, %zero, %one, %C, %zero, %scale, %W, %cb, %co, %mo, %epoch, %map, %q, %gate, %cache, %out):[index, index, index](index, index, index, index, index, f32, index, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)
 command.return
}
)";
  auto module =
      Link(source, {Fragment("lib/architectures/laguna", "implementation"),
                    Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_NE(module, nullptr);
  Observe(module.get(), "laguna-native-zero", false, {64u, 0u, 1u});
}

TEST_P(LinkedConfigTest, LagunaPrefillUnsupportedGeometryKeepsNative) {
  struct Shape {
    int qh, window, pool;
  };
  for (const auto shape :
       {Shape{32, 512, 1088}, Shape{48, 512, 1088}, Shape{64, 512, 960}}) {
    SCOPED_TRACE(std::to_string(shape.qh) + "/" + std::to_string(shape.window) +
                 "/" + std::to_string(shape.pool));
    std::ostringstream source;
    source
        << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
        << "func.def public pure inline @loomify.config.layer_info(%layer:index)->(index,index,index,index){ %qh=index.constant "
        << shape.qh << ":index\n %width=index.constant " << shape.qh * 128
        << ":index\n %W=index.constant " << shape.window
        << ":index\n %local=index.constant 1:index\n func.return %qh,%width,%W,%local:index,index,index,index }\n"
        << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
        << "%kind=index.constant 1:index\n%H=index.constant 128:index\n%rows=index.constant 32:index\n%qh=index.constant "
        << shape.qh
        << ":index\n%kh=index.constant 8:index\n%layer=index.constant 0:index\n%layers=index.constant 1:index\n%C=index.constant 1024:index\n%P=index.constant "
        << shape.pool << ":index\n%W=index.constant " << shape.window
        << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 16:offset\n%co=index.constant 12:offset\n%mo=index.constant 4:offset\n"
        << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
    auto module = Link(
        source.str(),
        {Fragment("lib/architectures/laguna", "implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_h128_implementation")});
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_NE(
        text.find("kernel.launch @llm.attention.window_rows_h128_softplus["),
        std::string::npos);
    for (const auto *leaf : {"gqa8", "gqa6"})
      EXPECT_EQ(
          text.find(
              std::string(
                  "kernel.launch @llm.platform.attention.flash_prefill_h128_") +
              leaf + "_softplus_window_bulk["),
          std::string::npos);
    Observe(module.get(),
            "laguna-native-fallback-" + std::to_string(shape.qh) + "-" +
                std::to_string(shape.pool),
            false);
  }
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa7H128PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 7, 1, 65, 128, true},
                       {32, 28, 4, 512, 576, true},
                       {128, 14, 2, 512, 0, true},
                       {512, 7, 1, 512, 512, true},
                       {17, 126, 18, 64, 128, true},
                       {32, 28, 4, 17, 64, true},
                       {32, 28, 4, 16, 64, false},
                       {16, 28, 4, 512, 576, false},
                       {1, 28, 4, 512, 576, false},
                       {32, 28, 4, 512, 448, false},
                       {32, 28, 4, 512, 575, false},
                       {32, 20, 4, 512, 576, false},
                       {17, 7, 1, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa7_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa7-h128-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H128Root(128, 28, 4, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa7_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
  Link(H128Root(513, 28, 4, 1024, 1024), H128Products(true), false,
       "llm.decoder.attend_h128");
  Link(H128Root(32, 129, 16, 512, 576), H128Products(true), false,
       "llm.decoder.attend_h128");
}

TEST_P(LinkedConfigTest, DirectFlash2UsesTargetAndExistingGeometry) {
  auto qwen3 =
      hrx::loomify_gguf::testing::Qwen3ModelFacts(4096, 1, true, 32, 8, 4096);
  auto qwen2 = hrx::loomify_gguf::testing::qwen2::ModelFacts(1536, 1, 8960);
  auto vision = qwen2;
  vision.family = "qwen2vl";
  vision.vision_language.emplace();
  vision.vision_language->rope_sections = {16, 16, 16, 16};
  vision.vision_language->interleaved_rope = false;
  auto incompatible = hrx::loomify_gguf::testing::Qwen3ModelFacts();
  struct Case {
    const hrx::model::ModelDescriptor *model;
    const char *platform;
    uint64_t prefill;
    bool direct;
    bool donor_preparation;
  };
  for (const auto &c : {
           Case{&qwen3, "amdgpu:gfx1151", 512, true, false},
           Case{&qwen3, "amdgpu:gfx11-generic", 512, false, false},
           Case{&qwen3, "amdgpu:gfx1151", 128, false, false},
           Case{&incompatible, "amdgpu:gfx1151", 512, false, false},
           Case{&qwen2, "amdgpu:gfx1151", 512, true, true},
           Case{&qwen2, "amdgpu:gfx1151", 128, false, false},
           Case{&vision, "amdgpu:gfx1151", 512, true, true},
       }) {
    SCOPED_TRACE(c.model->family + "/" + c.platform + "/" +
                 std::to_string(c.prefill));
    const auto *architecture = SelectArchitecture(c.model->family);
    const auto *platform = SelectPlatform(c.platform);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(*c.model, "fixture", {c.prefill, 4096},
                                    &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, c.prefill))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const bool direct =
        text.find(
            "kernel.launch @llm.platform.attention.loomfun_flash2_h128_gqa4[") !=
            std::string::npos ||
        text.find(
            "kernel.launch @llm.platform.attention.loomfun_flash2_h128_gqa6[") !=
            std::string::npos;
    EXPECT_EQ(direct, c.direct);
    EXPECT_EQ(
        text.find("kernel.launch @llm.attention.qwen2_donor_rope_store[") !=
            std::string::npos,
        c.donor_preparation);
  }
}

TEST_P(LinkedConfigTest, Qwen2Gqa7RopeSelectsFullPrefillProduct) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loomify_gguf::testing::qwen2::Catalog(3584, 1, 18944, 4),
      &descriptor, &error))
      << error;
  hrx::model::ModelDescriptor h64;
  ASSERT_TRUE(Qwen2H64Facts(&h64, &error)) << error;
  const auto *architecture = SelectArchitecture(descriptor.family);
  ASSERT_NE(architecture, nullptr);
  for (const auto &[model, selector, rows, token_owned] :
       std::vector<std::tuple<const hrx::model::ModelDescriptor *, const char *,
                              uint64_t, bool>>{
           {&descriptor, "amdgpu:gfx1151", 512, true},
           {&descriptor, "amdgpu:gfx1151", 128, false},
           {&descriptor, "amdgpu:gfx11-generic", 512, false},
           {&h64, "amdgpu:gfx1151", 512, false},
       }) {
    SCOPED_TRACE(std::string(selector) + "/" + std::to_string(rows) + "/h" +
                 std::to_string(model->key_head_width));
    const auto *platform = SelectPlatform(selector);
    ASSERT_NE(platform, nullptr);
    ConfigurationSettings settings{rows, 2560};
    settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(*model, "fixture", settings, &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, rows))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const auto check_root = [&](std::string_view name, bool expected) {
      const auto begin = text.find(name);
      ASSERT_NE(begin, std::string::npos);
      const auto end = text.find("\n}", begin);
      ASSERT_NE(end, std::string::npos);
      const std::string_view body(text.data() + begin, end - begin);
      EXPECT_EQ(
          body.find("kernel.launch @llm.attention.qwen2_donor_rope_store[") !=
              std::string::npos,
          expected);
      const bool small_head = model == &h64;
      EXPECT_EQ(body.find("kernel.launch @llm.attention.qk_rope_store_h64[") !=
                    std::string::npos,
                small_head);
      EXPECT_EQ(body.find("kernel.launch @llm.attention.qk_rope_store_h128[") !=
                    std::string::npos,
                !small_head);
    };
    check_root("@generated.qwen2_epoch(", token_owned);
    check_root("@generated.qwen2_decode_epoch(", false);
    ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loomify.attention.pool_capacity", "2688"}}, &error))
        << error;
  }
}

TEST_P(LinkedConfigTest, LlamaFusedRopeUsesTargetGeometryAndBulkRows) {
  auto llama = hrx::loomify_gguf::testing::LlamaModelFacts(
      4096, 128256, 14336, 1, 32, 14, false, true);
  auto incompatible = hrx::loomify_gguf::testing::LlamaModelFacts(
      3072, 128256, 8192, 1, 24, 14, false, true);
  struct Case {
    const hrx::model::ModelDescriptor *model;
    const char *platform;
    uint64_t prefill;
    bool fused;
  };
  for (const auto &c : {
           Case{&llama, "amdgpu:gfx1151", 64, true},
           Case{&llama, "amdgpu:gfx1151", 128, true},
           Case{&llama, "amdgpu:gfx1151", 256, true},
           Case{&llama, "amdgpu:gfx1151", 512, true},
           Case{&llama, "amdgpu:gfx1151", 32, false},
           Case{&llama, "amdgpu:gfx11-generic", 512, false},
           Case{&incompatible, "amdgpu:gfx1151", 128, false},
       }) {
    SCOPED_TRACE(std::string(c.platform) + "/" + std::to_string(c.prefill));
    const auto *architecture = SelectArchitecture(c.model->family);
    const auto *platform = SelectPlatform(c.platform);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(*c.model, "fixture", {c.prefill, 131072},
                                    &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, c.prefill))
        << error;
    Module module(raw, loomc_module_release);
    const bool fused =
        Text(module.get()).find("kernel.launch @llama32_rotary_publish_kv[") !=
        std::string::npos;
    EXPECT_EQ(fused, c.fused);
  }
}

TEST_P(LinkedConfigTest, CheckedSwiGLUPrefillUsesSameGateAcrossQwenFamilies) {
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(platform, nullptr);
  auto qwen = hrx::loomify_gguf::testing::qwen2::ModelFacts(1536, 1, 8960);
  auto vision = qwen;
  vision.family = "qwen2vl";
  vision.vision_language.emplace();
  vision.vision_language->rope_sections = {16, 16, 16, 16};
  vision.vision_language->interleaved_rope = false;

  for (const auto &descriptor : {qwen, vision}) {
    SCOPED_TRACE(descriptor.family);
    const auto *architecture = SelectArchitecture(descriptor.family);
    ASSERT_NE(architecture, nullptr);
    std::string error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {512, 2048}, &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, 512))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_NE(
        text.find(
            "kernel.launch @llm.platform.paired_projection.donor_m256_swiglu_f16["),
        std::string::npos);
    EXPECT_NE(
        text.find("kernel.launch @llm.platform.paired_projection.donor_m256["),
        std::string::npos);
  }
}

TEST_P(LinkedConfigTest, Qwen3P256K2560UsesQualifiedQ6Donor) {
  auto descriptor =
      hrx::loomify_gguf::testing::Qwen3ModelFacts(2560, 1, true, 32, 8, 9728);
  for (const auto &[platform_name, capacity, expected] :
       std::vector<std::tuple<const char *, uint64_t, bool>>{
           {"amdgpu:gfx1151", 512, true},
           {"amdgpu:gfx1151", 128, false},
           {"amdgpu:gfx11-generic", 512, false},
       }) {
    SCOPED_TRACE(std::string(platform_name) + "/" + std::to_string(capacity));
    const auto *architecture = SelectArchitecture(descriptor.family);
    const auto *platform = SelectPlatform(platform_name);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    std::string error;
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {capacity, 2048},
                                    &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, capacity))
        << error;
    Module module(raw, loomc_module_release);
    const bool selected =
        Text(module.get())
            .find("kernel.launch @llm.platform.q6k_donor_m256[") !=
        std::string::npos;
    EXPECT_EQ(selected, expected);
  }
}

TEST_P(LinkedConfigTest, P256K2048UsesQualifiedQ4Donors) {
  auto descriptor =
      hrx::loomify_gguf::testing::Qwen3ModelFacts(2048, 1, true, 16, 2, 4096);
  for (const auto &[platform_name, capacity, expected] :
       std::vector<std::tuple<const char *, uint64_t, bool>>{
           {"amdgpu:gfx1151", 512, true},
           {"amdgpu:gfx1151", 128, false},
           {"amdgpu:gfx11-generic", 512, false},
       }) {
    SCOPED_TRACE(std::string(platform_name) + "/" + std::to_string(capacity));
    const auto *architecture = SelectArchitecture(descriptor.family);
    const auto *platform = SelectPlatform(platform_name);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    std::string error;
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {capacity, 2048},
                                    &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, capacity))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q4k_donor_m256[") !=
                  std::string::npos,
              expected);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.paired_projection.donor_m256[") !=
            std::string::npos,
        expected);
  }
}

TEST_P(LinkedConfigTest, Qwen2GroupedDecodeRequiresTunedGqa7Geometry) {
  const auto *registered = SelectArchitecture("qwen2");
  ASSERT_NE(registered, nullptr);
  auto architecture = *registered;
  if (!Bytecode())
    architecture.implementation =
        "lib/architectures/qwen2/implementation_text.loom";

  struct Route {
    const char *platform;
    uint64_t hidden;
    uint64_t context;
    bool grouped;
    bool split_norm;
  };
  for (const auto &route : {
           Route{"amdgpu:gfx1151", 3584, 2048, true, true},
           Route{"amdgpu:gfx11-generic", 3584, 2048, false, false},
           Route{"amdgpu:gfx1151", 4096, 2048, false, true},
           Route{"amdgpu:gfx1151", 3584, 256, false, true},
       }) {
    SCOPED_TRACE(std::string(route.platform) + "/" +
                 std::to_string(route.hidden) + "/" +
                 std::to_string(route.context));
    const auto *platform = SelectPlatform(route.platform);
    ASSERT_NE(platform, nullptr);
    const auto catalog =
        hrx::loomify_gguf::testing::qwen2::Catalog(route.hidden, 1, 18944, 4);
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {32, route.context},
                                    &facts, &error))
        << error;
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(context.get(), workspace.get(),
                                      root.string(), facts.source, architecture,
                                      *platform, &raw, &error, false, nullptr,
                                      nullptr, facts.runtime_pool_defaults, 32))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const auto start = text.find("@generated.qwen2_decode_epoch(");
    ASSERT_NE(start, std::string::npos);
    const auto end = text.find("\n}", start);
    ASSERT_NE(end, std::string::npos);
    const std::string_view decode(text.data() + start, end - start);
    EXPECT_EQ(decode.find("kernel.launch @llm.rmsnorm.decoder_split_q8[") !=
                  std::string::npos,
              route.split_norm);
    if (route.split_norm) {
      EXPECT_EQ(decode.find("kernel.launch @llm.platform.projection."
                            "pack_split_q8_pair["),
                std::string::npos);
      EXPECT_NE(decode.find("blk.{}.attn_q.bias"), std::string::npos);
      EXPECT_NE(decode.find("blk.{}.attn_k.bias"), std::string::npos);
      EXPECT_NE(decode.find("blk.{}.attn_v.bias"), std::string::npos);
    }

    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.attention.decode_state[") !=
            std::string::npos,
        route.grouped);
    EXPECT_EQ(text.find("kernel.launch @llm.platform.attention."
                        "combine_decode_state_grouped[") != std::string::npos,
              route.grouped);
    EXPECT_NE(text.find("kernel.launch @llm.platform.attention."
                        "native_partition_h128["),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.platform.attention."
                        "combine_decode_state["),
              std::string::npos);
  }
}

TEST_P(LinkedConfigTest, Qwen2VlG7PrefillUsesCanonicalTextProductsAndLatePool) {
  // Reuse the owned ordinary fixture and the existing text-MRoPE conversion.
  auto catalog = hrx::loomify_gguf::testing::qwen2::Catalog(3584, 2, 18944, 4);
  catalog.architecture = "qwen2vl";
  for (auto &value : catalog.metadata)
    if (value.key.rfind("qwen2.", 0) == 0)
      value.key.replace(0, 5, "qwen2vl");
  hrx::model::MetadataRecord sections;
  sections.key = "qwen2vl.rope.dimension_sections";
  sections.source_type = 9;
  sections.element_type = 5;
  sections.element_count = 4;
  for (const int64_t value : {16, 24, 24, 0})
    sections.elements.push_back(value);
  catalog.metadata.push_back(sections);
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "qwen2vl");
  // Ordinary readers own the width at model level; mixed-head overrides are
  // optional.
  ASSERT_EQ(descriptor.key_head_width, 128u);
  for (const auto &layer : descriptor.layers) {
    ASSERT_EQ(layer.query_heads, 28u);
    ASSERT_EQ(layer.kv_heads, 4u);
  }
  ConfigurationSettings settings{32, 512};
  settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loomify_gguf::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/qwen2vl", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("qwen2vl", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.qwen2vl_epoch"}, true, &raw, &error, nullptr, nullptr,
      facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa7_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("config.get @loomify.attention.pool_capacity"),
            std::string::npos);
  for (const char *pool : {"512", "576"}) {
    ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loomify.attention.pool_capacity", pool}}, &error))
        << error;
    loomc_module_t *copy = nullptr;
    ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                      loomc_allocator_system(), &copy)));
    Module bound(copy, loomc_module_release);
    loomc_config_binding_t binding{
        loomc_make_cstring_view("loomify.attention.pool_capacity"),
        loomc_make_cstring_view(pool)};
    loomc_module_config_options_t options{};
    options.config.bindings = &binding;
    options.config.binding_count = 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_result_t *configured = nullptr;
    ASSERT_TRUE(
        Ok(loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                     loomc_allocator_system(), &configured)));
    Owner<loomc_result_t, loomc_result_release> result(configured,
                                                       loomc_result_release);
    ASSERT_TRUE(configured && loomc_result_succeeded(configured))
        << Diagnostics(configured);
    Observe(bound.get(),
            "ordinary-prefill-gqa7-h128-actual-qwen2vl-pool-" +
                std::string(pool),
            false, {}, "generated.qwen2vl_epoch");
  }
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa1H128PrefillUsesProductionProductsAndCustomForwarding) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 1, 1, 65, 128, true},
                       {32, 40, 40, 512, 576, true},
                       {128, 4, 4, 512, 0, true},
                       {512, 1, 1, 512, 512, true},
                       {17, 64, 64, 64, 128, true},
                       {32, 40, 40, 17, 64, true},
                       {32, 40, 40, 16, 64, false},
                       {16, 40, 40, 512, 576, false},
                       {1, 40, 40, 512, 576, false},
                       {32, 40, 40, 512, 448, false},
                       {32, 40, 40, 512, 575, false},
                       {32, 12, 4, 512, 576, false},
                       {32, 65, 65, 512, 576, false}}) {
    for (const bool forwarded : {false, true}) {
      SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                   std::to_string(c.capacity) + "/" + std::to_string(c.pool) +
                   (forwarded ? "/custom" : "/ordinary"));
      auto module =
          Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool, forwarded),
               H128Products(true));
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa1_precise_bulk[") !=
              std::string::npos,
          c.bulk);
      if (c.bulk) {
        EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                  std::string::npos);
        Observe(module.get(),
                "ordinary-prefill-gqa1-h128-r" + std::to_string(c.rows) +
                    "-qh" + std::to_string(c.qh) + "-c" +
                    std::to_string(c.capacity) + "-p" + std::to_string(c.pool) +
                    (forwarded ? "-custom" : "-ordinary"),
                false);
      }
    }
  }
  auto raw = Link(H128Root(32, 40, 40, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  EXPECT_EQ(Text(raw.get()).find("flash_prefill_h128_gqa1_precise_bulk"),
            std::string::npos);
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa3H128PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 3, 1, 65, 128, true},
                       {32, 24, 8, 512, 576, true},
                       {128, 6, 2, 512, 0, true},
                       {512, 3, 1, 512, 512, true},
                       {17, 126, 42, 64, 128, true},
                       {32, 24, 8, 17, 64, true},
                       {32, 24, 8, 16, 64, false},
                       {16, 24, 8, 512, 576, false},
                       {1, 24, 8, 512, 576, false},
                       {32, 24, 8, 512, 448, false},
                       {32, 24, 8, 512, 575, false},
                       {32, 40, 8, 512, 576, false},
                       {32, 24, 8, 8192, 8256, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.capacity) + "/" + std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa3_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk)
      Observe(module.get(),
              "ordinary-prefill-gqa3-h128-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-c" + std::to_string(c.capacity) +
                  "-p" + std::to_string(c.pool),
              false);
  }
  auto raw = Link(H128Root(32, 24, 8, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  EXPECT_EQ(Text(raw.get()).find("flash_prefill_h128_gqa3_precise_bulk"),
            std::string::npos);
}

TEST_P(LinkedConfigTest, LearnedSinkPrefillKeepsTypedBindingAndFallback) {
  struct Case {
    int h, rows, qh, kh, window, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 32, 32, 4, 513, 576, true},
                       {64, 32, 64, 8, 128, 576, true},
                       {128, 16, 32, 4, 0, 576, false},
                       {64, 1, 64, 8, 128, 576, false},
                       {128, 32, 16, 4, 513, 576, false},
                       {64, 32, 64, 8, 128, 448, false}}) {
    SCOPED_TRACE(std::to_string(c.h) + "/" + std::to_string(c.rows) + "/" +
                 std::to_string(c.pool));
    std::ostringstream source;
    source
        << "template.decl @llm.attention.decode_sink_rows(%H:index,%R:index,%QH:index,%KH:index,%C:index,%W:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:view<[%QH]xf32>,%out:buffer)\n"
        << "command.def public @proof.root() launch(%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:buffer,%out:buffer){\n"
        << "%H=index.constant " << c.h << ":index\n%R=index.constant " << c.rows
        << ":index\n%QH=index.constant " << c.qh
        << ":index\n%KH=index.constant " << c.kh
        << ":index\n%C=index.constant 512:index\n%W=index.constant " << c.window
        << ":index\n%P=index.constant " << c.pool
        << ":index\n%stride=index.constant " << c.kh * c.h * 2
        << ":offset\n%origin=index.constant 0:offset\n%vo=index.constant "
        << c.pool * c.kh * c.h * 2
        << ":offset\n%scale=scalar.constant 0.125:f32\n%sink_view=buffer.view %sinks[%origin]:buffer -> view<[%QH]xf32>\n"
        << "template.apply<@llm.attention.decode_sink_rows>(%H,%R,%QH,%KH,%C,%W,%P,%scale,%stride,%origin,%vo,%origin,%origin,%origin,%origin,%control,%map,%query,%cache,%sink_view,%out):(index,index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,view<[%QH]xf32>,buffer)\ncommand.return\n}\n";
    auto module = Link(
        source.str(),
        {Fragment("lib/architectures/flint", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_paged16_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_h128_implementation")});
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const auto leaf = "kernel.launch @llm.platform.attention.flash_prefill_h" +
                      std::to_string(c.h) + "_gqa8_sink_window_bulk[";
    EXPECT_EQ(text.find(leaf) != std::string::npos, c.bulk);
    Observe(module.get(),
            "sink-prefill-" + std::to_string(c.h) + "-" +
                std::to_string(c.rows) + "-" + std::to_string(c.qh) + "-" +
                std::to_string(c.pool),
            false);
  }
}

TEST_P(LinkedConfigTest, MusePreparedElementPrefillKeepsFallbackAndZeroGrid) {
  struct Case {
    int rows, qh, kh, capacity, pool, window;
    bool bulk;
  };
  for (const auto c : {Case{32, 32, 2, 512, 576, 0, true},
                       {32, 32, 2, 512, 576, 2048, true},
                       {17, 128, 8, 128, 256, 2048, true},
                       {16, 32, 2, 512, 576, 0, false},
                       {1, 32, 2, 512, 576, 2048, false},
                       {32, 16, 2, 512, 576, 0, false},
                       {32, 32, 2, 512, 448, 0, false},
                       {0, 32, 2, 512, 576, 0, false}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.pool) + "/" + std::to_string(c.window));
    std::ostringstream source;
    source
        << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
        << "func.def public pure inline @loomify.config.layer_window(%layer:index)->(index,index){ %W=index.constant "
        << c.window << ":index\n %local=index.constant " << int(c.window != 0)
        << ":index\n func.return %W,%local:index,index }\n"
        << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
        << "%kind=index.constant 2:index\n%H=index.constant 128:index\n%rows=index.constant "
        << c.rows << ":index\n%qh=index.constant " << c.qh
        << ":index\n%kh=index.constant " << c.kh
        << ":index\n%layer=index.constant 1:index\n%layers=index.constant 2:index\n%C=index.constant "
        << c.capacity << ":index\n%P=index.constant " << c.pool
        << ":index\n%W=index.constant " << c.window
        << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 256:offset\n%co=index.constant 12:offset\n%mo=index.constant 2048:offset\n"
        << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
    auto module = Link(
        source.str(),
        {Fragment("lib/architectures/muse-glimmer", "implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_h128_implementation")});
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa16_element_window_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.rows == 0)
      Observe(module.get(), "muse-element-native-zero", false, {32u, 0u, 1u});
    else
      Observe(module.get(),
              "muse-element-" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-pool" + std::to_string(c.pool) +
                  "-window" + std::to_string(c.window),
              false);
  }
}

TEST_P(LinkedConfigTest, PartialGatedPrefillRetainsMinimumAndStaticExtent) {
  struct Case {
    int rows, qh, kh, capacity, pool, window;
    bool bulk;
  };
  for (const int kind : {0, 2}) {
    for (const auto c : {Case{32, 32, 2, 128, 256, 0, true},
                         {32, 32, 2, 17, 64, 0, true},
                         {32, 32, 2, 16, 64, 0, false},
                         {32, 32, 2, 128, 256, 2048, true},
                         {16, 32, 2, 128, 256, 0, false},
                         {32, 32, 2, 128, 64, 0, false}}) {
      const int heads = kind == 0 ? c.qh / 4 : c.qh;
      SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                   std::to_string(c.pool) + "/" + std::to_string(c.window));
      std::ostringstream source;
      source
          << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
          << "func.def public pure inline @loomify.config.layer_window(%layer:index)->(index,index){ %W=index.constant "
          << c.window << ":index\n %local=index.constant " << int(c.window != 0)
          << ":index\n func.return %W,%local:index,index }\n"
          << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
          << "%kind=index.constant " << kind
          << ":index\n%H=index.constant 128:index\n%rows=index.constant "
          << c.rows << ":index\n%qh=index.constant " << heads
          << ":index\n%kh=index.constant " << c.kh
          << ":index\n%layer=index.constant 1:index\n%layers=index.constant 2:index\n%C=index.constant "
          << c.capacity << ":index\n%P=index.constant " << c.pool
          << ":index\n%W=index.constant " << c.window
          << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 256:offset\n%co=index.constant 12:offset\n%mo=index.constant 2048:offset\n"
          << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
      auto module = Link(
          source.str(),
          {Fragment(kind == 0 ? "lib/architectures/lfm3"
                              : "lib/architectures/muse-glimmer",
                    "implementation"),
           Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
           Product(
               "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
           Fragment("lib/platforms/amdgpu/gfx11",
                    "attention_h128_implementation")});
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const std::string leaf =
          kind == 2
              ? "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa16_element_window_bulk["
          : c.window
              ? "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_window_bulk["
              : "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_bulk[";
      const auto at = text.find(leaf);
      EXPECT_EQ(at != std::string::npos, c.bulk);
      if (c.bulk) {
        const auto root = text.substr(0, text.find("\nkernel.def"));
        std::smatch minimum;
        ASSERT_TRUE(std::regex_search(
            root, minimum,
            std::regex(R"(index\.cmp uge, [^,\n]+, (%[\w.$]+) : index)")));
        EXPECT_NE(root.find(minimum[1].str() + " = index.constant 17 : index"),
                  std::string::npos);
        const auto args = text.find("](", at) + 2;
        const auto extent = text.substr(args, text.find(',', args) - args);
        EXPECT_NE(root.find(extent + " = index.constant " +
                            std::to_string(c.rows) + " : index"),
                  std::string::npos);
      }
      Observe(module.get(),
              "partial-gate-k" + std::to_string(kind) + "-r" +
                  std::to_string(c.rows) + "-qh" + std::to_string(c.qh) +
                  "-pool" + std::to_string(c.pool) + "-window" +
                  std::to_string(c.window),
              false);
    }
  }
}

TEST_P(LinkedConfigTest, Phi3G3PrefillPreservesPartialFactorsAndLatePool) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loomify_gguf::testing::Phi3Catalog(), &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "phi3");
  ASSERT_EQ(descriptor.key_head_width, 128u);
  ASSERT_EQ(descriptor.rope.width, 96u);
  for (const auto &layer : descriptor.layers) {
    ASSERT_EQ(layer.query_heads, 24u);
    ASSERT_EQ(layer.kv_heads, 8u);
  }
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  for (const int capacity : {512, 8192}) {
    SCOPED_TRACE(capacity);
    ConfigurationSettings settings{32, uint64_t(capacity)};
    settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
        << error;
    const std::string factor =
        capacity > 4096 ? "rope_factors_long" : "rope_factors_short";
    const std::string other =
        capacity > 4096 ? "rope_factors_short" : "rope_factors_long";
    EXPECT_EQ(std::count_if(facts.parameters.begin(), facts.parameters.end(),
                            [&](const auto &p) { return p.role == factor; }),
              1);
    EXPECT_EQ(std::count_if(facts.parameters.begin(), facts.parameters.end(),
                            [&](const auto &p) { return p.role == other; }),
              0);
    facts.source += hrx::loomify_gguf::testing::StopFacts({});
    std::vector<std::string> products{
        Fragment("lib/architectures/phi3", "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts("phi3", *platform))
      products.push_back(Product(provider));
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products,
        {"generated.phi3_epoch"}, true, &raw, &error, nullptr, nullptr,
        facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    EXPECT_NE(
        Text(module.get())
            .find(
                "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa3_precise_bulk["),
        std::string::npos);
    EXPECT_NE(
        Text(module.get()).find("config.get @loomify.attention.pool_capacity"),
        std::string::npos);
    for (const int pool : {capacity, capacity + 64}) {
      const auto value = std::to_string(pool);
      ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
          context.get(), workspace.get(), module.get(),
          {{"loomify.attention.pool_capacity", value}}, &error))
          << error;
      loomc_module_t *copy = nullptr;
      ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                        loomc_allocator_system(), &copy)));
      Module bound(copy, loomc_module_release);
      loomc_config_binding_t binding{
          loomc_make_cstring_view("loomify.attention.pool_capacity"),
          loomc_make_cstring_view(value.c_str())};
      loomc_module_config_options_t options{};
      options.config.bindings = &binding;
      options.config.binding_count = 1;
      options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
      loomc_result_t *configured = nullptr;
      ASSERT_TRUE(
          Ok(loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                       loomc_allocator_system(), &configured)));
      Owner<loomc_result_t, loomc_result_release> result(configured,
                                                         loomc_result_release);
      ASSERT_TRUE(configured && loomc_result_succeeded(configured))
          << Diagnostics(configured);
      Observe(bound.get(),
              "ordinary-prefill-gqa3-h128-phi-c" + std::to_string(capacity) +
                  "-pool" + value,
              false, {}, "generated.phi3_epoch");
    }
  }
}

TEST_P(LinkedConfigTest, Phi3NonG3PrefillKeepsNativeOwner) {
  // GQA2 is an admitted custom shape whose prior fallback is raw F32 rows,
  // rather than the ordinary decoder's paired GQA2 arithmetic policy.
  auto descriptor =
      hrx::loomify_gguf::testing::Phi3ModelFacts(2, 2048, 8192, 16, 8);
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {32, 512}, &facts, &error))
      << error;
  facts.source += hrx::loomify_gguf::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/phi3", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("phi3", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.phi3_epoch"}, true, &raw, &error))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
  EXPECT_EQ(text.find("kernel.launch @llm.platform.attention.flash_prefill_"),
            std::string::npos);
  EXPECT_EQ(
      text.find("kernel.launch @llm.platform.attention.h128_gqa2_rows_pair["),
      std::string::npos);
  Observe(module.get(), "phi-native-nong3-prefill-gqa2", false, {},
          "generated.phi3_epoch");
}
