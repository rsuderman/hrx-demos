// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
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
#include "lib/loomify/testing/publication_fixture.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/testing/configuration_fixture.h"
#include "lib/loomify/testing/llama_f16_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
namespace hrx::loomify_gguf {
namespace {
::testing::AssertionResult Ok(loomc_status_t status) {
  auto message = loomc_status_message(status);
  std::string copy(message.data ? message.data : "", message.size);
  bool ok = loomc_status_is_ok(status);
  loomc_status_free(status);
  return ok ? ::testing::AssertionSuccess()
            : ::testing::AssertionFailure() << copy;
}
std::string Diagnostics(loomc_result_t *result) {
  std::string text;
  if (!result)
    return "no result";
  for (size_t i = 0; i < loomc_result_diagnostic_count(result); ++i) {
    auto *d = loomc_result_diagnostic_at(result, i);
    text.append(d->message.data, d->message.size);
    text += '\n';
  }
  return text;
}
void Compile(loomc_context_t *context, loomc_workspace_t *workspace,
             loomc_target_environment_t *environment, loomc_module_t *module,
             const char *name, bool expect_success = true) {
  std::vector<loomc_request_t *> requests;
  loomc_target_profile_t *profile = nullptr;
  ASSERT_TRUE(Ok(loomc_target_profile_select(
      environment, loomc_make_cstring_view("amdgpu:gfx1100"),
      loomc_allocator_system(), &profile)));
  auto root = loomc_make_cstring_view(name);
  loomc_cmd_program_module_options_t options{};
  options.type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_MODULE_OPTIONS;
  options.structure_size = sizeof(options);
  options.root_symbols = &root;
  options.root_symbol_count = 1;
  options.target_profile = profile;
  options.request_sink.publish = [](void *user, loomc_request_t *request) {
    static_cast<std::vector<loomc_request_t *> *>(user)->push_back(request);
    return loomc_ok_status();
  };
  options.request_sink.user_data = &requests;
  loomc_product_t *product = nullptr;
  loomc_result_t *result = nullptr;
  const auto build_status = loomc_cmd_program_product_build_module(
      workspace, module, &options, loomc_allocator_system(), &product, &result);
  const bool built = loomc_status_is_ok(build_status) && result &&
                     loomc_result_succeeded(result) && product;
  loomc_status_free(build_status);
  if (!built) {
    EXPECT_FALSE(expect_success) << Diagnostics(result);
    // Rejection may originate in the operation or its shared encoding/extent
    // admission helpers; unrelated materialization failures are not evidence.
    if (!expect_success)
      EXPECT_NE(Diagnostics(result).find("llm.embedding."), std::string::npos)
          << Diagnostics(result);
    if (result)
      loomc_result_release(result);
    if (product)
      loomc_product_release(product);
    for (auto *request : requests)
      loomc_request_release(request);
    loomc_target_profile_release(profile);
    return;
  }
  if (result)
    loomc_result_release(result);
  if (product)
    loomc_product_release(product);
  EXPECT_FALSE(requests.empty());
  loomc_compiler_t *compiler = nullptr;
  ASSERT_TRUE(Ok(loomc_compiler_create(context, nullptr,
                                       loomc_allocator_system(), &compiler)));
  bool rejected = false;
  for (auto *request : requests) {
    loomc_module_t *leaf = nullptr;
    result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context, workspace, loomc_request_source(request), nullptr,
        loomc_allocator_system(), &leaf, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    result = nullptr;
    loomc_compile_artifact_options_t compile{};
    compile.type = LOOMC_STRUCTURE_TYPE_COMPILE_ARTIFACT_OPTIONS;
    compile.structure_size = sizeof(compile);
    compile.target_profile = profile;
    const auto compile_status =
        loomc_compile_artifact(compiler, workspace, nullptr, leaf, &compile,
                               loomc_allocator_system(), &result);
    const bool accepted = loomc_status_is_ok(compile_status) && result &&
                          loomc_result_succeeded(result);
    loomc_status_free(compile_status);
    if (expect_success) {
      EXPECT_TRUE(accepted) << Diagnostics(result);
    } else if (!accepted) {
      rejected = true;
      EXPECT_NE(Diagnostics(result).find("llm.embedding."), std::string::npos)
          << Diagnostics(result);
    }
    if (result && loomc_result_succeeded(result)) {
      EXPECT_GT(loomc_result_artifact_count(result), 0u);
    }
    if (result)
      loomc_result_release(result);
    loomc_module_release(leaf);
    loomc_request_release(request);
  }
  if (!expect_success)
    EXPECT_TRUE(rejected);
  loomc_compiler_release(compiler);
  loomc_target_profile_release(profile);
}

class ConfiguredLlamaModelTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(Ok(loomc_target_environment_create_amdgpu(
        loomc_allocator_system(), &environment)));
    loomc_context_target_options_t target{};
    target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target.target_environment = environment;
    loomc_context_options_t options{};
    options.next = &target;
    ASSERT_TRUE(
        Ok(loomc_context_create(&options, loomc_allocator_system(), &context)));
    ASSERT_TRUE(Ok(
        loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace)));
    const char *directory = std::getenv("TEST_SRCDIR");
    const char *name = std::getenv("TEST_WORKSPACE");
    ASSERT_NE(directory, nullptr);
    ASSERT_NE(name, nullptr);
    root = std::string(directory) + "/" + name;
  }
  void TearDown() override {
    if (workspace)
      loomc_workspace_release(workspace);
    if (context)
      loomc_context_release(context);
    if (environment)
      loomc_target_environment_release(environment);
  }
  std::string Text(const loom_module_t *module, loom_string_id_t id) {
    auto text = loom_string_table_get(&module->strings, id);
    return std::string(text.data, text.size);
  }
  const loom_op_t *Definition(const loom_module_t *module, const char *name) {
    for (size_t i = 0; i < module->symbols.count; ++i) {
      const auto &symbol = module->symbols.entries[i];
      if (symbol.name_id != LOOM_STRING_ID_INVALID &&
          Text(module, symbol.name_id) == name)
        return symbol.defining_op;
    }
    return nullptr;
  }
  int64_t Constant(const loom_module_t *module, loom_value_id_t value) {
    auto *op = loom_value_def_op(loom_module_value(module, value));
    EXPECT_TRUE(op && loom_index_constant_isa(op));
    if (!op || !loom_index_constant_isa(op))
      return -1;
    auto attribute = loom_index_constant_value(op);
    EXPECT_EQ(attribute.kind, LOOM_ATTR_I64);
    return attribute.i64;
  }
  void InspectPrepared(loomc_module_t *module,
                       const model::ModelDescriptor &descriptor) {
    const size_t layers = descriptor.layers.size();
    const uint64_t hidden = descriptor.embedding_width;
    const uint64_t vocabulary = descriptor.vocabulary_size;
    loomc_module_interop_view_t view{};
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module, loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    const auto *epoch = Definition(view.module, "generated.llama_epoch");
    ASSERT_TRUE(epoch && loom_command_def_isa(epoch));
    const auto *epoch_body =
        loom_region_const_entry_block(loom_command_def_body(epoch));
    ASSERT_EQ(epoch_body->arg_count, 7u);
    std::vector<const loom_op_t *> boundary;
    for (const auto *op = epoch_body->first_op; op; op = op->next_op)
      if (loom_buffer_alloca_isa(op) || loom_command_launch_isa(op) ||
          loom_kernel_launch_isa(op))
        boundary.push_back(op);
    ASSERT_EQ(boundary.size(), 3u);
    ASSERT_TRUE(loom_buffer_alloca_isa(boundary[0]));
    EXPECT_EQ(
        Constant(view.module, loom_buffer_alloca_byte_length(boundary[0])), 16);
    const auto selected_ids = loom_op_const_results(boundary[0])[0];
    ASSERT_TRUE(loom_command_launch_isa(boundary[1]));
    EXPECT_EQ(
        Text(view.module,
             view.module->symbols
                 .entries[loom_command_launch_callee(boundary[1]).symbol_id]
                 .name_id),
        "loomify.llama.model");
    const auto model_args = loom_command_launch_bindings(boundary[1]);
    ASSERT_EQ(model_args.count, 7u);
    for (size_t j = 0; j < 6; ++j)
      EXPECT_EQ(model_args.values[j], epoch_body->arg_ids[j]);
    EXPECT_EQ(model_args.values[6], selected_ids);
    ASSERT_TRUE(loom_kernel_launch_isa(boundary[2]));
    EXPECT_EQ(
        Text(view.module,
             view.module->symbols
                 .entries[loom_kernel_launch_callee(boundary[2]).symbol_id]
                 .name_id),
        "loomify_publish_epoch_id");
    const auto publication_args = loom_kernel_launch_arguments(boundary[2]);
    ASSERT_EQ(publication_args.count, 3u);
    EXPECT_EQ(publication_args.values[0], epoch_body->arg_ids[2]);
    EXPECT_EQ(publication_args.values[1], selected_ids);
    EXPECT_EQ(publication_args.values[2], epoch_body->arg_ids[6]);
    const auto *model = Definition(view.module, "loomify.llama.model");
    ASSERT_TRUE(model && loom_command_def_isa(model));
    const auto *wrapper =
        loom_region_const_entry_block(loom_command_def_body(model));
    ASSERT_EQ(wrapper->arg_count, 7u);
    std::vector<const loom_op_t *> execution_calls;
    for (const auto *op = wrapper->first_op; op; op = op->next_op)
      if (loom_command_launch_isa(op))
        execution_calls.push_back(op);
    ASSERT_EQ(execution_calls.size(), 1u);
    const auto *call = execution_calls.front();
    EXPECT_EQ(Text(view.module,
                   view.module->symbols
                       .entries[loom_command_launch_callee(call).symbol_id]
                       .name_id),
              "loomify.llama.execute");
    const auto execution_rows = loom_command_launch_specializations(call);
    ASSERT_EQ(execution_rows.count, 1u);
    const auto rows = Constant(view.module, execution_rows.values[0]);
    EXPECT_GT(rows, 0);
    EXPECT_LE(rows, 512);
    const auto execution_args = loom_command_launch_bindings(call);
    ASSERT_EQ(execution_args.count, 7u);
    for (size_t j = 0; j < 7; ++j)
      EXPECT_EQ(execution_args.values[j], wrapper->arg_ids[j]);
    const auto *execute = Definition(view.module, "loomify.llama.execute");
    ASSERT_TRUE(execute && loom_command_def_isa(execute));
    const auto *body =
        loom_region_const_entry_block(loom_command_def_body(execute));
    ASSERT_EQ(body->arg_count, 8u);
    loom_value_id_t count_value = 0;
    size_t layer = 0;
    for (const auto *op = body->first_op; op; op = op->next_op) {
      if (!loom_command_launch_isa(op))
        continue;
      auto callee = loom_command_launch_callee(op);
      ASSERT_LT(callee.symbol_id, view.module->symbols.count);
      EXPECT_EQ(Text(view.module,
                     view.module->symbols.entries[callee.symbol_id].name_id),
                "loomify.llama.layer");
      auto specializations = loom_command_launch_specializations(op);
      ASSERT_EQ(specializations.count, 4u);
      EXPECT_EQ(Constant(view.module, specializations.values[0]),
                int64_t(layer));
      EXPECT_EQ(Constant(view.module, specializations.values[1]), 0);
      EXPECT_EQ(specializations.values[2], body->arg_ids[0]);
      EXPECT_EQ(Constant(view.module, specializations.values[3]), 12);
      auto bindings = loom_command_launch_bindings(op);
      ASSERT_EQ(bindings.count, 6u);
      for (size_t j = 0; j < 5; ++j)
        EXPECT_EQ(bindings.values[j], body->arg_ids[j + 1]);
      const auto *count_alloc =
          loom_value_def_op(loom_module_value(view.module, bindings.values[5]));
      ASSERT_TRUE(count_alloc && loom_buffer_alloca_isa(count_alloc));
      EXPECT_EQ(
          Constant(view.module, loom_buffer_alloca_byte_length(count_alloc)),
          12);
      if (count_value != 0)
        EXPECT_EQ(bindings.values[5], count_value);
      count_value = bindings.values[5];
      ++layer;
    }
    EXPECT_EQ(layer, layers);
    // Inspect native inlining of that prepared call sequence, not maintained
    // source text: concrete parameter identities must follow each layer's ABI.
    const bool raw_model =
        std::any_of(descriptor.globals.begin(), descriptor.globals.end(),
                    [](const auto &binding) {
                      return binding.role == "token_embedding" &&
                             binding.tensor.storage_type == 1;
                    });
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(Ok(
        loomc_module_clone(module, workspace, loomc_allocator_system(), &raw)));
    std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> expanded(
        raw, loomc_module_release);
    if (!raw_model) {
      loomc_pass_program_t *passes = nullptr;
      result = nullptr;
      ASSERT_TRUE(Ok(loomc_pass_program_create_from_pipeline_text(
          context,
          loomc_make_cstring_view(
              "inline-callables,canonicalize,select-templates{rewrite=inline},canonicalize"),
          nullptr, loomc_allocator_system(), &passes, &result)));
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
      std::unique_ptr<loomc_pass_program_t,
                      decltype(&loomc_pass_program_release)>
          owned_passes(passes, loomc_pass_program_release);
      result = nullptr;
      ASSERT_TRUE(
          Ok(loomc_pass_program_run(passes, workspace, expanded.get(), nullptr,
                                    loomc_allocator_system(), &result)));
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
    }
    if (raw_model) {
      // Normalize original linked source, before the legacy inspector rewrites
      // device templates in a different preparation context. Use the same
      // fixed-point materialization as real exports, without guessing passes.
      loomc_source_t *raw_source = nullptr;
      ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
          module, nullptr, loomc_allocator_system(), &raw_source)));
      std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> source(
          raw_source, loomc_source_release);
      const auto contents = loomc_source_contents(source.get());
      const std::string text(reinterpret_cast<const char *>(contents.data),
                             contents.data_length);
      loomc_module_t *normalized = nullptr;
      std::string error;
      ASSERT_TRUE(LinkConfiguredProducts(context, workspace, text, {},
                                         {"generated.llama_epoch"}, true,
                                         &normalized, &error))
          << error;
      expanded.reset(normalized);
    }
    result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        expanded.get(), loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    const auto *root = Definition(view.module, "generated.llama_epoch");
    ASSERT_TRUE(root && loom_command_def_isa(root));
    std::vector<std::string> keys;
    std::set<std::string> global_keys;
    std::set<std::string> embedding_kernels;
    size_t embedding_count = 0;
    size_t raw_projections = 0, fixed_raw_heads = 0, activation_packs = 0;
    size_t pending_projections = 0;
    std::multiset<std::string> observed_launches;
    uint32_t embedding_tag = 0;
    for (const auto &binding : descriptor.globals)
      if (binding.role == "token_embedding")
        embedding_tag = binding.tensor.storage_type;
    std::function<void(const loom_region_t *)> collect = [&](const loom_region_t
                                                                 *region) {
      for (size_t b = 0; b < region->block_count; ++b)
        for (const auto *op = region->blocks[b]->first_op; op;
             op = op->next_op) {
          const auto spelling =
              loom_op_vtable_name(loom_op_vtable(view.module, op));
          if (std::string(spelling.data, spelling.size) == "template.apply")
            ++pending_projections;
          if (loom_command_parameter_isa(op)) {
            auto key = Text(view.module, loom_command_parameter_pattern(op));
            auto substitutions = loom_command_parameter_substitutions(op);
            for (size_t i = 0; i < substitutions.count; ++i) {
              auto position = key.find("{}");
              EXPECT_NE(position, std::string::npos);
              if (position != std::string::npos)
                key.replace(position, 2,
                            std::to_string(Constant(view.module,
                                                    substitutions.values[i])));
            }
            if (key.rfind("blk.", 0) == 0)
              keys.push_back(std::move(key));
            else
              global_keys.insert(std::move(key));
          }
          if (loom_kernel_launch_isa(op)) {
            const auto callee = loom_kernel_launch_callee(op);
            const auto name =
                Text(view.module,
                     view.module->symbols.entries[callee.symbol_id].name_id);
            observed_launches.insert(name);
            if (name == "llm.projection.f16_rows_kernel") {
              ++raw_projections;
              const auto args = loom_kernel_launch_arguments(op);
              ASSERT_EQ(args.count, 8u);
              const auto *fixed_op = loom_value_def_op(
                  loom_module_value(view.module, args.values[2]));
              ASSERT_TRUE(fixed_op && loom_scalar_constant_isa(fixed_op));
              const auto fixed_attr = loom_scalar_constant_value(fixed_op);
              ASSERT_EQ(fixed_attr.kind, LOOM_ATTR_I64);
              const auto fixed = fixed_attr.i64;
              if (fixed == 1) {
                ++fixed_raw_heads;
                EXPECT_EQ(Constant(view.module, args.values[1]), vocabulary);
              } else {
                EXPECT_EQ(fixed, -1);
              }
            }
            if (name.rfind("ggml_quantize_q8_1_x4", 0) == 0)
              ++activation_packs;
            if (name == "llm.token_embedding_epoch_f32") {
              ++embedding_count;
              embedding_kernels.insert(name);
              const auto workloads = loom_kernel_launch_workloads(op);
              ASSERT_EQ(workloads.count, 1u);
              EXPECT_EQ(Constant(view.module, workloads.values[0]), rows);
              const auto args = loom_kernel_launch_arguments(op);
              ASSERT_EQ(args.count, 8u);
              EXPECT_EQ(Constant(view.module, args.values[0]), hidden);
              EXPECT_EQ(Constant(view.module, args.values[1]), vocabulary);
              EXPECT_EQ(Constant(view.module, args.values[2]), embedding_tag);
            }
          }
          for (size_t i = 0; i < op->region_count; ++i)
            collect(loom_op_regions(op)[i]);
        }
    };
    collect(loom_command_def_body(root));
    std::vector<std::string> expected;
    for (size_t i = 0; i < layers; ++i)
      for (const char *suffix :
           {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
            "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"})
        expected.push_back("blk." + std::to_string(i) + "." + suffix +
                           ".weight");
    EXPECT_EQ(keys, expected);
    std::set<std::string> expected_globals;
    for (const auto &binding : descriptor.globals) {
      expected_globals.insert(binding.tensor.name);
    }
    EXPECT_EQ(global_keys, expected_globals);
    EXPECT_EQ(embedding_count, 1u);
    if (embedding_tag == 1) {
      EXPECT_EQ(pending_projections, 0u);
      std::ostringstream launches;
      const size_t expected_raw = rows > 16 ? 1 : layers * 7 + 1;
      if (raw_projections != expected_raw)
        for (const auto &name : observed_launches)
          launches << name << '\n';
      EXPECT_EQ(raw_projections, expected_raw) << launches.str();
      if (rows > 16) {
        EXPECT_EQ(
            observed_launches.count("llm.platform.regular_projection.codec1"),
            layers * 5);
        EXPECT_EQ(observed_launches.count("llm.platform.paired_projection"),
                  layers);
      }
      EXPECT_EQ(fixed_raw_heads, 1u);
      EXPECT_EQ(activation_packs, 0u);
    }
    EXPECT_EQ(embedding_kernels,
              std::set<std::string>{"llm.token_embedding_epoch_f32"});
  }
  using Module =
      std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)>;
  void Link(const ConfigurationFacts &facts, const char *product, Module *out,
            bool success = true, const std::string &extra_source = {},
            const char *entry_symbol = "generated.llama_epoch") {
    loomc_source_options_t source_options{};
    source_options.format = LOOMC_SOURCE_FORMAT_TEXT;
    source_options.storage = LOOMC_SOURCE_STORAGE_COPY;
    source_options.identifier =
        loomc_make_cstring_view("llama-model-test-config");
    // Plain descriptor fixture: explicit publication identities are test data,
    // while the public builder derives these from its real GGUF vocabulary.
    const std::string source_text =
        ::hrx::loomify_gguf::testing::StopFacts({128001, 128008, 128009}) +
        facts.source + extra_source;
    source_options.contents =
        loomc_make_byte_span(source_text.data(), source_text.size());
    loomc_source_t *source = nullptr;
    ASSERT_TRUE(Ok(loomc_source_create(&source_options,
                                       loomc_allocator_system(), &source)));
    loomc_module_t *raw_config = nullptr;
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context, workspace, source, nullptr, loomc_allocator_system(),
        &raw_config, &result)));
    Module config(raw_config, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_source_release(source);
    loomc_module_t *raw_product = nullptr;
    result = nullptr;
    auto path = root + "/lib/architectures/llama/" + product;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(path.c_str()), nullptr,
        loomc_allocator_system(), &raw_product, &result)));
    Module implementation(raw_product, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_module_t *raw_targets = nullptr;
    result = nullptr;
    const auto target_path =
        root + "/lib/platforms/amdgpu/gfx11/targets.loombc";
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(target_path.c_str()),
        nullptr, loomc_allocator_system(), &raw_targets, &result)));
    Module targets(raw_targets, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    // This standalone native-link fixture supplies its platform providers
    // explicitly, including the sole owner of split-context definitions.
    loomc_module_t *raw_projection = nullptr;
    result = nullptr;
    const auto projection_path =
        root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc";
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(projection_path.c_str()),
        nullptr, loomc_allocator_system(), &raw_projection, &result)));
    Module projection(raw_projection, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_module_t *raw_attention = nullptr;
    result = nullptr;
    const auto attention_path =
        root +
        "/lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc";
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(attention_path.c_str()),
        nullptr, loomc_allocator_system(), &raw_attention, &result)));
    Module attention(raw_attention, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_module_t *raw_decode = nullptr;
    result = nullptr;
    const auto decode_path =
        root +
        "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc";
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(decode_path.c_str()),
        nullptr, loomc_allocator_system(), &raw_decode, &result)));
    Module decode(raw_decode, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_linker_t *raw_linker = nullptr;
    ASSERT_TRUE(Ok(loomc_linker_create(context, nullptr,
                                       loomc_allocator_system(), &raw_linker)));
    std::unique_ptr<loomc_linker_t, decltype(&loomc_linker_release)> linker(
        raw_linker, loomc_linker_release);
    const loomc_link_module_provider_t providers[] = {
        {config.get(), loomc_make_cstring_view("configuration"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {implementation.get(), loomc_make_cstring_view("implementation"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {targets.get(), loomc_make_cstring_view("platform"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {projection.get(), loomc_make_cstring_view("scaled-F16 projection"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {attention.get(), loomc_make_cstring_view("H128 attention"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {decode.get(), loomc_make_cstring_view("singleton decode attention"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT}};
    const loomc_string_view_t roots[] = {loomc_make_cstring_view(entry_symbol)};
    loomc_link_options_t options{};
    options.type = LOOMC_STRUCTURE_TYPE_LINK_OPTIONS;
    options.structure_size = sizeof(options);
    options.mode = LOOMC_LINK_MODE_LINK;
    options.module_providers = providers;
    options.module_provider_count = 6;
    options.root_symbols = roots;
    options.root_symbol_count = 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_module_t *raw = nullptr;
    result = nullptr;
    const auto status =
        loomc_link_module(linker.get(), workspace, &options, &raw, &result);
    Module linked(raw, loomc_module_release);
    const bool accepted = loomc_status_is_ok(status) && result &&
                          loomc_result_succeeded(result) && linked;
    if (success)
      EXPECT_TRUE(accepted) << Diagnostics(result);
    else
      EXPECT_FALSE(accepted);
    loomc_status_free(status);
    if (result)
      loomc_result_release(result);
    if (accepted)
      *out = std::move(linked);
  }
  void Build(const model::ModelDescriptor &descriptor, uint64_t rows,
             bool materialize, bool text_product = false) {
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "immutable-gguf", {rows, 513},
                                    &facts, &error))
        << error;
    Module built(nullptr, loomc_module_release);
    Link(facts,
         text_product ? "implementation_text.loom" : "implementation.loombc",
         &built);
    ASSERT_TRUE(built);
    loomc_pass_program_t *raw_passes = nullptr;
    loomc_result_t *result = nullptr;
    // Match the production command-only unroll scope. Generic device matrix
    // loops retain their own target-compilation schedule.
    const std::string pipeline_text = R"loom(
pass.pipeline<module> @prepare pipeline {
  for func {
    canonicalize
    where op(name = "command.def") {
      unroll-scf-for
    }
    canonicalize
  }
}
)loom";
    loomc_source_options_t pipeline_options{};
    pipeline_options.format = LOOMC_SOURCE_FORMAT_TEXT;
    pipeline_options.storage = LOOMC_SOURCE_STORAGE_COPY;
    pipeline_options.identifier = loomc_make_cstring_view("llama-test-passes");
    pipeline_options.contents =
        loomc_make_byte_span(pipeline_text.data(), pipeline_text.size());
    loomc_source_t *raw_pipeline_source = nullptr;
    ASSERT_TRUE(Ok(loomc_source_create(
        &pipeline_options, loomc_allocator_system(), &raw_pipeline_source)));
    std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)>
        pipeline_source(raw_pipeline_source, loomc_source_release);
    loomc_module_t *raw_pipeline = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context, workspace, pipeline_source.get(), nullptr,
        loomc_allocator_system(), &raw_pipeline, &result)));
    Module pipeline(raw_pipeline, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    result = nullptr;
    ASSERT_TRUE(Ok(loomc_pass_program_create_from_module_symbol(
        pipeline.get(), loomc_make_cstring_view("prepare"), nullptr,
        loomc_allocator_system(), &raw_passes, &result)));
    std::unique_ptr<loomc_pass_program_t, decltype(&loomc_pass_program_release)>
        passes(raw_passes, loomc_pass_program_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    result = nullptr;
    ASSERT_TRUE(
        Ok(loomc_pass_program_run(passes.get(), workspace, built.get(), nullptr,
                                  loomc_allocator_system(), &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    InspectPrepared(built.get(), descriptor);
    facts = {}; // linked source owns its configuration independently.
    for (auto format :
         {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
      loomc_module_serialize_options_t options{};
      options.format = format;
      loomc_source_t *source = nullptr;
      ASSERT_TRUE(Ok(loomc_module_serialize_to_source(
          built.get(), &options, loomc_allocator_system(), &source)));
      loomc_module_t *loaded = nullptr;
      result = nullptr;
      ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
          context, workspace, source, nullptr, loomc_allocator_system(),
          &loaded, &result)));
      Module roundtrip(loaded, loomc_module_release);
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
      loomc_source_release(source);
      if (materialize && format == LOOMC_SOURCE_FORMAT_BYTECODE) {
        Compile(context, workspace, environment, loaded,
                "generated.llama_epoch");
      }
    }
  }
  loomc_target_environment_t *environment = nullptr;
  loomc_context_t *context = nullptr;
  loomc_workspace_t *workspace = nullptr;
  std::string root;
};
TEST_F(ConfiguredLlamaModelTest, PhaseAndCapacitySelectPublicMatrixRoutes) {
  auto print = [&](loomc_module_t *module) {
    loomc_source_t *raw = nullptr;
    EXPECT_TRUE(Ok(loomc_module_serialize_text_to_source(
        module, nullptr, loomc_allocator_system(), &raw)));
    if (!raw)
      return std::string{};
    std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> text(
        raw, loomc_source_release);
    const auto bytes = loomc_source_contents(raw);
    return std::string(reinterpret_cast<const char *>(bytes.data),
                       bytes.data_length);
  };
  auto occurrences = [](const std::string &text, const std::string &needle) {
    size_t count = 0, at = 0;
    while ((at = text.find(needle, at)) != std::string::npos) {
      ++count;
      at += needle.size();
    }
    return count;
  };
  const auto descriptor = testing::LlamaModelFacts(3072, 128256, 8192, 1);
  for (uint64_t rows : {1u, 16u, 17u, 128u, 512u})
    for (int phase : {0, 1})
      for (bool attention : {true, false})
        for (bool text_product : {true, false}) {
          const std::string label =
              std::string(attention ? "attention" : "ffn") + "_c" +
              std::to_string(rows) + "_p" + std::to_string(phase) +
              (text_product ? "_source" : "_bc");
          SCOPED_TRACE(label);
          ConfigurationFacts facts;
          std::string error;
          ASSERT_TRUE(DeriveConfiguration(descriptor, "immutable-gguf",
                                          {rows, 1024}, &facts, &error))
              << error;
          const std::string entry = "probe." + label;
          std::ostringstream extra;
          extra
              << (attention
                      ? "command.decl @loomify.llama.attention(%L:index,%phase:index,%C:index,%origin:offset) launch(%parameters:buffer,%normalized:buffer,%residual:buffer,%count:buffer,%control:buffer,%map:buffer,%cache:buffer)\n"
                      : "command.decl @loomify.llama.ffn(%L:index,%phase:index,%C:index) launch(%parameters:buffer,%residual:buffer,%count:buffer)\n");
          extra
              << "command.def public @" << entry
              << "() launch(%parameters:buffer,%normalized:buffer,%residual:buffer,%count:buffer,%control:buffer,%map:buffer,%cache:buffer) {\n"
              << "  %L=index.constant 0:index\n  %phase=index.constant "
              << phase << ":index\n  %C=index.constant " << rows
              << ":index\n  %origin=index.constant 12:offset\n";
          if (attention)
            extra
                << "  command.launch @loomify.llama.attention[%L,%phase,%C,%origin](%parameters,%normalized,%residual,%count,%control,%map,%cache):[index,index,index,offset](buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n";
          else
            extra
                << "  command.launch @loomify.llama.ffn[%L,%phase,%C](%parameters,%residual,%count):[index,index,index](buffer,buffer,buffer)\n";
          extra << "  command.return\n}\n";
          Module linked(nullptr, loomc_module_release);
          Link(facts,
               text_product ? "implementation_text.loom"
                            : "implementation.loombc",
               &linked, true, extra.str(), entry.c_str());
          ASSERT_TRUE(linked);
          loomc_module_t *raw = nullptr;
          const bool expanded =
              LinkConfiguredProducts(context, workspace, print(linked.get()),
                                     {}, {entry.c_str()}, true, &raw, &error);
          Module materialized(raw, loomc_module_release);
          const char *dump =
              std::getenv("LOOMIFY_PLATFORM_MATERIALIZATION_DIR");
          if (dump) {
            std::filesystem::create_directories(dump);
            std::ofstream(std::filesystem::path(dump) /
                          (label + ".configuration.loom"))
                << testing::StopFacts({128001, 128008, 128009}) << facts.source
                << extra.str();
          }
          if (!attention && phase == 1 && rows != 1) {
            EXPECT_FALSE(expanded);
            EXPECT_NE(error.find("loomify.ffn.decode_rows"), std::string::npos)
                << error;
            if (dump)
              std::ofstream(std::filesystem::path(dump) /
                            (label + ".rejection.txt"))
                  << error;
            continue;
          }
          ASSERT_TRUE(expanded) << error;
          ASSERT_TRUE(materialized);
          const std::string ir = print(materialized.get());
          const bool promoted = phase == 0 && rows > 16;
          const size_t preparations = occurrences(
              ir, "kernel.launch @llm.projection.prepare_scaled_f16[");
          const size_t pairs =
              occurrences(ir, "kernel.launch @llm.platform.paired_projection[");
          if (promoted) {
            EXPECT_EQ(preparations, attention ? 2u : 1u) << ir;
            EXPECT_EQ(pairs, attention ? 0u : 1u) << ir;
            if (attention)
              EXPECT_EQ(
                  occurrences(
                      ir,
                      "kernel.launch @llm.platform.regular_projection.codec"),
                  4u)
                  << ir;
            else
              EXPECT_EQ(
                  occurrences(
                      ir, "kernel.launch @llm.projection.rmsnorm_scaled_f16["),
                  1u)
                  << ir;
          } else {
            EXPECT_EQ(preparations, 0u) << ir;
            EXPECT_EQ(pairs, 0u) << ir;
            EXPECT_EQ(
                occurrences(
                    ir, "kernel.launch @llm.platform.regular_projection.codec"),
                0u)
                << ir;
            EXPECT_EQ(
                occurrences(
                    ir, "kernel.launch @llm.projection.rmsnorm_scaled_f16["),
                0u)
                << ir;
          }
          loomc_module_interop_view_t view{};
          loomc_result_t *result = nullptr;
          ASSERT_TRUE(Ok(loomc_module_get_interop_view(
              materialized.get(), loomc_allocator_system(), &view, &result)));
          ASSERT_TRUE(result && loomc_result_succeeded(result))
              << Diagnostics(result);
          loomc_result_release(result);
          const auto *root = Definition(view.module, entry.c_str());
          ASSERT_TRUE(root && loom_command_def_isa(root));
          const auto *block =
              loom_region_const_entry_block(loom_command_def_body(root));
          const int64_t physical = promoted ? ((rows + 63) / 64) * 64 : rows;
          std::multiset<int64_t> allocations;
          for (const auto *op = block->first_op; op; op = op->next_op) {
            if (loom_buffer_alloca_isa(op))
              allocations.insert(
                  Constant(view.module, loom_buffer_alloca_byte_length(op)));
            if (!loom_kernel_launch_isa(op))
              continue;
            const auto callee = loom_kernel_launch_callee(op);
            const auto name =
                Text(view.module,
                     view.module->symbols.entries[callee.symbol_id].name_id);
            const auto args = loom_kernel_launch_arguments(op);
            if (name.rfind("llm.platform.regular_projection.codec", 0) == 0) {
              ASSERT_GE(args.count, 2u);
              EXPECT_EQ(Constant(view.module, args.values[0]), rows);
              EXPECT_EQ(Constant(view.module, args.values[1]), physical);
            }
            if (name == "llm.platform.paired_projection") {
              ASSERT_GE(args.count, 4u);
              EXPECT_EQ(Constant(view.module, args.values[2]), rows);
              EXPECT_EQ(Constant(view.module, args.values[3]), physical);
            }
          }
          if (attention && promoted) {
            EXPECT_GE(allocations.count(physical * 3072 * 4), 2u);
            EXPECT_GE(allocations.count(physical * 1024 * 4), 2u);
            EXPECT_GE(allocations.count(rows * 3072 * 4), 2u);
          }
          if (dump) {
            const auto path = std::filesystem::path(dump) / (label + ".loombc");
            loomc_module_serialize_options_t options{};
            options.format = LOOMC_SOURCE_FORMAT_BYTECODE;
            ASSERT_TRUE(Ok(loomc_module_serialize_to_path(
                materialized.get(), &options,
                loomc_make_cstring_view(path.c_str()),
                loomc_allocator_system())));
            std::ofstream(std::filesystem::path(dump) / (label + ".loom"))
                << ir;
          }
        }
}

TEST_F(ConfiguredLlamaModelTest, MiniCpmIndependentAttentionGeometry) {
  auto descriptor =
      testing::LlamaModelFacts(1536, 130560, 4608, 24, 16, 12, false, false);
  descriptor.rms_epsilon = 1e-6;
  descriptor.rope.base = 5000000;
  descriptor.training_context = 131072;
  uint64_t offset = 4096;
  auto rebind = [&](model::TensorBinding &binding) {
    auto &t = binding.tensor;
    const auto a = uint64_t(t.normalized_extents[0]);
    const auto b = uint64_t(t.normalized_extents[1]);
    t.byte_size = t.storage_type == 0
                      ? a * b * 4
                      : a / 256 * b * (t.storage_type == 12 ? 144 : 210);
    t.absolute_offset = offset;
    offset += (t.byte_size + 255) / 256 * 256;
  };
  for (auto &binding : descriptor.globals)
    rebind(binding);
  for (auto &layer : descriptor.layers) {
    layer.kv_heads = 2;
    for (auto &binding : layer.tensors) {
      auto &t = binding.tensor;
      if (binding.role == "query")
        t.normalized_extents[1] = 2048;
      if (binding.role == "key" || binding.role == "value")
        t.normalized_extents[1] = 256;
      if (binding.role == "attention_output")
        t.normalized_extents[0] = 2048;
      if (binding.role == "query" || binding.role == "key")
        t.storage_type = 12;
      if (binding.role == "value" || binding.role == "ffn_down")
        t.storage_type = layer.index % 2 ? 12 : 14;
      rebind(binding);
    }
  }
  for (bool text : {false, true})
    Build(descriptor, 3, false, text);
}
TEST_F(ConfiguredLlamaModelTest, RealMiniCpmNumericalModel) {
  const char *path = std::getenv("LOOMIFY_TEST_MINICPM_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable MiniCPM GGUF gate";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::ModelDescriptor descriptor;
  model::GgufCatalog catalog;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "llama");
  ASSERT_EQ(descriptor.layers.size(), 24u);
  ASSERT_EQ(descriptor.embedding_width, 1536u);
  ASSERT_EQ(descriptor.vocabulary_size, 130560u);
  ASSERT_FALSE(descriptor.output_tied_to_embedding);
  for (const auto &layer : descriptor.layers) {
    EXPECT_EQ(layer.query_heads, 16u);
    EXPECT_EQ(layer.kv_heads, 2u);
    EXPECT_EQ(layer.feed_forward_width, 4608u);
  }
  for (bool text : {false, true})
    Build(descriptor, 17, true, text);
}
TEST_F(ConfiguredLlamaModelTest, RealGgufMaintainedArchitectureAndEpochRoot) {
  const char *path = std::getenv("LOOMIFY_TEST_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable Llama GGUF gate";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::ModelDescriptor descriptor;
  std::string error;
  model::GgufCatalog catalog;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "llama");
  file.reset();
  ASSERT_EQ(descriptor.layers.size(), 28u);
  auto down = [&](size_t layer) {
    for (const auto &t : descriptor.layers[layer].tensors)
      if (t.role == "ffn_down")
        return t.tensor.storage_type;
    return uint32_t(0);
  };
  EXPECT_EQ(down(0), 14u);
  EXPECT_EQ(down(1), 14u);
  EXPECT_EQ(down(3), 12u);
  Build(descriptor, 1, false, true);
  Build(descriptor, 128, true);
}
TEST_F(ConfiguredLlamaModelTest, Q8TiedAndIndependentHeadProducts) {
  for (bool independent : {false, true})
    for (uint64_t rows : {8, 17})
      for (bool text : {false, true})
        Build(testing::LlamaQ8ModelFacts(independent), rows, false, text);
}
TEST_F(ConfiguredLlamaModelTest, RawHalfUsesExistingCompleteModelPrograms) {
  for (uint64_t rows : {1, 8, 17, 64})
    for (bool text : {false, true}) {
      Build(testing::LlamaF16ModelFacts(), rows, false, text);
      Build(testing::LlamaF16ModelFacts(), rows, true, text);
    }
}
TEST_F(ConfiguredLlamaModelTest, RealRawHalfDescriptorReachesBothProductForms) {
  const char *path = std::getenv("LOOMIFY_TEST_LLAMA_F16_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable raw F16 Llama GGUF";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog catalog;
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.layers.size(), 28u);
  ASSERT_EQ(descriptor.vocabulary_size, 128256u);
  ASSERT_TRUE(descriptor.output_tied_to_embedding);
  std::vector<const model::TensorRecord *> tensors;
  for (const auto &binding : descriptor.globals)
    tensors.push_back(&binding.tensor);
  for (const auto &layer : descriptor.layers)
    for (const auto &binding : layer.tensors)
      tensors.push_back(&binding.tensor);
  std::set<std::string> half_matrices, full_vectors;
  for (const auto *tensor : tensors) {
    const bool matrix = tensor->rank == 2;
    ASSERT_EQ(tensor->storage_type, matrix ? 1u : 0u) << tensor->name;
    (matrix ? half_matrices : full_vectors).insert(tensor->name);
  }
  // Physical identities deduplicate the tied output alias. A Q8 checkpoint of
  // the same geometry must fail before Build's conditional raw-path checks.
  ASSERT_EQ(half_matrices.size(), 197u);
  ASSERT_EQ(full_vectors.size(), 58u);
  for (bool text : {false, true}) {
    Build(descriptor, 8, false, text);
    Build(descriptor, 17, true, text);
  }
}

TEST_F(ConfiguredLlamaModelTest,
       DeclarativeSizeAndQuantVariantsUseMaintainedProducts) {
  for (uint64_t hidden : {1024u, 2048u}) {
    SCOPED_TRACE(hidden);
    auto descriptor = testing::LlamaModelFacts(hidden, 32768, 2 * hidden, 2,
                                               hidden / 128, 14, true, false);
    if (hidden == 2048) {
      uint64_t next = 4096;
      std::map<std::string, model::TensorRecord> identities;
      auto retag = [&](model::TensorBinding &binding) {
        auto &tensor = binding.tensor;
        const auto old = identities.find(tensor.name);
        if (old != identities.end()) {
          tensor = old->second;
          return;
        }
        if (tensor.rank == 2)
          tensor.storage_type = 8;
        ASSERT_TRUE(model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0],
            tensor.normalized_extents[1], &tensor.byte_size));
        tensor.absolute_offset = next;
        next += (tensor.byte_size + 255) / 256 * 256;
        identities.emplace(tensor.name, tensor);
      };
      for (auto &binding : descriptor.globals)
        retag(binding);
      for (auto &layer : descriptor.layers)
        for (auto &binding : layer.tensors)
          retag(binding);
    }
    for (uint64_t rows : {1u, 17u})
      for (bool text : {false, true})
        Build(descriptor, rows, false, text);
  }
}
TEST_F(ConfiguredLlamaModelTest, FullDescriptorFixtureUsesMaintainedProducts) {
  for (bool text : {false, true})
    Build(testing::LlamaModelFacts(), 128, false, text);
}
TEST_F(ConfiguredLlamaModelTest,
       PlainLlamaUsesOnlyActualBindingsInBothProducts) {
  for (bool text : {false, true})
    for (uint64_t rows : {8u, 64u})
      Build(testing::LlamaPlainModelFacts(), rows, false, text);
}
TEST_F(ConfiguredLlamaModelTest, RotaryFactorSourcesCompileForBothHeadWidths) {
  // Always compile the ordinary-factor branch, even without cached real models.
  // Stored-factor checkpoints must retain the same H/2 tensor contract.
  for (uint64_t head_width : {64u, 128u})
    for (bool checkpoint_factors : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "head_width=" << head_width
                   << " checkpoint_factors=" << checkpoint_factors);
      auto descriptor = testing::LlamaModelFacts(2048, 128256, 8192, 1, 16, 14,
                                                 true, checkpoint_factors);
      descriptor.key_head_width = descriptor.value_head_width = head_width;
      descriptor.rope.width = head_width;
      descriptor.layers[0].query_heads = 2048 / head_width;
      descriptor.layers[0].kv_heads = 1024 / head_width;
      for (auto &binding : descriptor.globals)
        if (binding.role == "rope_frequencies") {
          binding.tensor.normalized_extents[0] = head_width / 2;
          binding.tensor.byte_size = 4 * (head_width / 2);
        }
      for (bool text : {false, true})
        Build(descriptor, 17, true, text);
    }
}
TEST_F(ConfiguredLlamaModelTest,
       RealHyperclovaxUsesMaintainedArchitectureAndEpochRoot) {
  const char *path = std::getenv("LOOMIFY_TEST_HYPERCLOVAX_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable HyperCLOVAX GGUF gate";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog catalog;
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "llama");
  ASSERT_EQ(descriptor.layers.size(), 24u);
  EXPECT_FALSE(descriptor.output_tied_to_embedding);
  for (bool text : {false, true})
    for (uint64_t rows : {8u, 64u})
      Build(descriptor, rows, true, text);
}
TEST_F(ConfiguredLlamaModelTest,
       AlteredScalarDataReachesRotaryAndAttentionProviders) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::LlamaModelFacts(), "fixture", {},
                                  &facts, &error))
      << error;
  // Scalar leaf sensitivity does not widen full-model geometry admission.
  for (const auto &entry : std::vector<std::pair<std::string, std::string>>{
           {"loomify.model.rotary_step", "0.75"},
           {"loomify.model.attention_scale", "0.125"}}) {
    const auto start = facts.source.find("config.def @" + entry.first + " = ");
    ASSERT_NE(start, std::string::npos);
    facts.source.replace(start, facts.source.find('\n', start) - start,
                         "config.def @" + entry.first + " = " + entry.second +
                             " : f32");
  }
  for (const char *product :
       {"implementation_text.loom", "implementation.loombc"}) {
    Module module(nullptr, loomc_module_release);
    Link(facts, product, &module);
    ASSERT_TRUE(module);
    // LINK resolves configuration definitions but need not fold config.get.
    // Inspect the same canonicalized representation used by prepared products.
    loomc_pass_program_t *passes = nullptr;
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_pass_program_create_from_pipeline_text(
        context, loomc_make_cstring_view("canonicalize"), nullptr,
        loomc_allocator_system(), &passes, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    result = nullptr;
    ASSERT_TRUE(
        Ok(loomc_pass_program_run(passes, workspace, module.get(), nullptr,
                                  loomc_allocator_system(), &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_pass_program_release(passes);
    loomc_module_interop_view_t view{};
    result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module.get(), loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    for (const auto &entry : std::vector<std::pair<const char *, float>>{
             {"llama32_rotary_query", 0.75f},
             {"llama32_publish_kv", 0.75f},
             {"llama32_attention_rows", 0.125f}}) {
      const auto *kernel = Definition(view.module, entry.first);
      ASSERT_TRUE(kernel && loom_kernel_def_isa(kernel)) << entry.first;
      size_t uses = 0;
      std::function<void(const loom_region_t *)> inspect =
          [&](const loom_region_t *region) {
            for (size_t b = 0; b < region->block_count; ++b)
              for (const auto *op = region->blocks[b]->first_op; op;
                   op = op->next_op) {
                const auto spelling =
                    loom_op_vtable_name(loom_op_vtable(view.module, op));
                if (std::string(spelling.data, spelling.size) ==
                    "template.apply") {
                  for (size_t i = 0; i < op->operand_count; ++i) {
                    const auto *operand = loom_module_value(
                        view.module, loom_op_const_operands(op)[i]);
                    // Buffer and position arguments have no defining operation.
                    // The public IR accessor requires excluding block
                    // arguments.
                    if (loom_value_is_block_arg(operand))
                      continue;
                    const auto *value = loom_value_def_op(operand);
                    if (!value || !loom_scalar_constant_isa(value))
                      continue;
                    const auto attribute = loom_scalar_constant_value(value);
                    if (attribute.kind == LOOM_ATTR_F64 &&
                        float(attribute.f64) == entry.second)
                      ++uses;
                  }
                }
                for (size_t i = 0; i < op->region_count; ++i)
                  inspect(loom_op_regions(op)[i]);
              }
          };
      inspect(loom_kernel_def_body(kernel));
      EXPECT_GT(uses, 0u) << entry.first;
    }
  }
}
TEST_F(ConfiguredLlamaModelTest, EmbeddingOperationAdmitsItsOwnStaticFacts) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::LlamaPlainModelFacts(), "asset", {},
                                  &facts, &error))
      << error;
  // Root the real production operation directly. A full-model root would let
  // unrelated unresolved FFN/projection templates mask the intended failure.
  struct Case {
    uint64_t rows;
    uint64_t hidden;
    uint64_t vocabulary;
    uint32_t tag;
    uint64_t bytes;
    bool accepted;
  };
  for (const auto *product :
       {"implementation_text.loom", "implementation.loombc"}) {
    for (const auto c : {
             Case{8, 512, 3, 12, 864, true},
             Case{8, 512, 3, 13, 1056, true},
             Case{8, 512, 3, 14, 1260, true},
             Case{513, 256, 128257, 12, 18469008, true},
             Case{513, 256, 128257, 13, 22573232, true},
             Case{513, 256, 128257, 14, 26933970, true},
             Case{2048, 256, 3, 12, 432, true},
             Case{8, 512, 3, 8, 1632, true},
             Case{8, 32768, 3, 8, 104448, true},
             Case{8, 33024, 3, 8, 105264, false},
             // The operation supports F16 gathers independently of full-model
             // mapper/head admission. Its table still requires exact extents.
             Case{8, 512, 3, 1, 3072, true},
             Case{8, 512, 3, 1, 3071, false},
             Case{8, 512, 3, 1, 3073, false},
             Case{8, 512, 3, 99, 3072, false},
             Case{8, 513, 3, 12, 864, false},
             Case{8, 512, 0, 12, 864, false},
             Case{0, 512, 3, 12, 864, false},
             Case{2049, 512, 3, 12, 864, false},
             Case{8, 512, 3, 14, 1259, false},
             Case{8, 512, 3, 14, 1261, false},
             Case{8, 256, 2147483649, 12, 309237645456, false},
             // Table multiplication would exceed the signed index domain,
             // while the independent output extent still fits.
             Case{8, 1099511627776, 2147483648, 14, 1, false},
             // A valid one-row table does not permit output rows*hidden*4
             // to wrap. Every literal itself remains representable.
             Case{8, 1152921504606846976, 1, 12, 648518346341351424, false},
         }) {
      SCOPED_TRACE(::testing::Message()
                   << product << " rows=" << c.rows << " hidden=" << c.hidden
                   << " vocab=" << c.vocabulary << " tag=" << c.tag
                   << " bytes=" << c.bytes);
      if (c.accepted) {
        uint64_t encoded_bytes = 0;
        ASSERT_TRUE(model::EncodedTensorByteSize(c.tag, c.hidden, c.vocabulary,
                                                 &encoded_bytes));
        EXPECT_EQ(encoded_bytes, c.bytes);
      }
      const std::string entry =
          "template.decl @llm.embedding.epoch_f32(%r:index,%h:index,%v:index,%t:index,%b:index,%e:buffer,%c:buffer,%i:buffer,%w:view<[%b]xi8>,%o:view<[%r]x[%h]xf32>)\n"
          "command.def @embedding.contract() launch(%e:buffer,%c:buffer,%i:buffer,%w:buffer,%o:buffer) {\n"
          " %r = index.constant " +
          std::to_string(c.rows) +
          " : index\n"
          " %h = index.constant " +
          std::to_string(c.hidden) +
          " : index\n"
          " %v = index.constant " +
          std::to_string(c.vocabulary) +
          " : index\n"
          " %t = index.constant " +
          std::to_string(c.tag) +
          " : index\n"
          " %b = index.constant " +
          std::to_string(c.bytes) +
          " : index\n"
          " %z = index.constant 0 : offset\n"
          " %table = buffer.view %w[%z] : buffer -> view<[%b]xi8>\n"
          " %out = buffer.view %o[%z] : buffer -> view<[%r]x[%h]xf32>\n"
          " template.apply<@llm.embedding.epoch_f32>(%r,%h,%v,%t,%b,%e,%c,%i,%table,%out) : (index,index,index,index,index,buffer,buffer,buffer,view<[%b]xi8>,view<[%r]x[%h]xf32>)\n"
          " command.return\n}\n";
      Module module(nullptr, loomc_module_release);
      Link(facts, product, &module, true, entry, "embedding.contract");
      ASSERT_TRUE(module);
      Compile(context, workspace, environment, module.get(),
              "embedding.contract", c.accepted);
    }
  }
}
TEST_F(ConfiguredLlamaModelTest, ServingPoolRemainsLateThroughMaterialization) {
  auto model = testing::LlamaModelFacts();
  model.layers.resize(1);
  ConfigurationSettings settings{8, 4096};
  settings.runtime_pool_keys = {"loomify.attention.pool_capacity"};
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(model, "asset", settings, &facts, &error))
      << error;
  const std::string config =
      facts.source + testing::StopFacts({128001, 128008, 128009});
  for (const auto *product :
       {"implementation_text.loom", "implementation.loombc"}) {
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProducts(
        context, workspace, config,
        {root + "/lib/architectures/llama/" + product,
         root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
         root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
        {"generated.llama_epoch"}, true, &raw, &error, nullptr, nullptr,
        {{"loomify.attention.pool_capacity", "4096"}}))
        << error;
    Module module(raw, loomc_module_release);
    for (bool bytecode : {false, true}) {
      loomc_source_t *source = nullptr;
      loomc_module_serialize_options_t options{};
      options.format =
          bytecode ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
      ASSERT_TRUE(Ok(loomc_module_serialize_to_source(
          module.get(), &options, loomc_allocator_system(), &source)));
      std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> owned(
          source, loomc_source_release);
      loomc_module_t *roundtrip = nullptr;
      loomc_result_t *result = nullptr;
      ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
          context, workspace, source, nullptr, loomc_allocator_system(),
          &roundtrip, &result)));
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
      Module reloaded(roundtrip, loomc_module_release);
      for (const auto *capacity : {"4096", "74880"})
        ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
            context, workspace, reloaded.get(),
            {{"loomify.attention.pool_capacity", capacity}}, &error))
            << error;
    }
  }
}
TEST_F(ConfiguredLlamaModelTest, LatePoolAdmissionRemainsStrict) {
  const auto check = [&](const std::string &declarations,
                         const hrx::loom::LateConfiguration &late,
                         bool accepted) {
    const auto text = declarations +
                      "func.def public @pool_probe() -> (index) {\n"
                      " %pool = config.get @pool : index\n"
                      " func.return %pool : index\n}\n";
    loomc_module_t *raw = nullptr;
    std::string error;
    EXPECT_EQ(LinkConfiguredProducts(
                  context, workspace, text, {},
                  declarations.find("@other_probe") == std::string::npos
                      ? std::vector<const char *>{"pool_probe"}
                      : std::vector<const char *>{"pool_probe", "other_probe"},
                  true, &raw, &error, nullptr, nullptr, late),
              accepted)
        << error;
    if (raw)
      loomc_module_release(raw);
  };
  check("config.decl @pool : index\n", {{"pool", "4096"}}, true);
  check("config.decl @pool : index\n", {}, false);
  check("config.decl @pool : f32\n", {{"pool", "4096"}}, false);
  check("config.decl @pool : index\n", {{"absent", "4096"}}, false);
  check("config.decl @pool : index\n", {{"pool", "4096"}, {"pool", "4096"}},
        false);
  check("config.decl @pool : index\n", {{"pool", "invalid"}}, false);
  check("config.def @pool = 4096 : index\n", {{"pool", "74880"}}, false);
  check(
      "config.decl @pool : index\nconfig.decl @other : index\n"
      "func.def public @other_probe() -> (index) {\n %o = config.get @other : index\n func.return %o : index\n}\n",
      {{"pool", "4096"}}, false);
}
TEST_F(ConfiguredLlamaModelTest, MissingLiveConfigOrProviderRejects) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::LlamaModelFacts(), "asset", {},
                                  &facts, &error))
      << error;
  // The real relocatable product has its shared declarations. Omit its
  // platform implementations to isolate provider rejection from source parsing.
  loomc_module_t *missing_provider = nullptr;
  EXPECT_FALSE(LinkConfiguredProducts(
      context, workspace,
      facts.source + testing::StopFacts({128001, 128008, 128009}),
      {root + "/lib/architectures/llama/implementation.loombc"},
      {"generated.llama_epoch"}, true, &missing_provider, &error));
  EXPECT_EQ(missing_provider, nullptr);
  EXPECT_FALSE(error.empty());
  Module out(nullptr, loomc_module_release);
  const auto begin = facts.source.find("config.def @loomify.model.hidden_size");
  ASSERT_NE(begin, std::string::npos);
  facts.source.erase(begin, facts.source.find('\n', begin) - begin + 1);
  Link(facts, "implementation.loombc", &out, false);
  EXPECT_FALSE(out);
}
} // namespace
} // namespace hrx::loomify_gguf
