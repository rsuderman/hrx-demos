// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/native_linking.h"
#include "loomc/context.h"
#include "loomc/link_index.h"
#include "loomc/source.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <memory>

namespace hrx::loom {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;

TEST(NativeRootDefinitions, MatchesLinkIndexWithoutRewritingTheModule) {
  loomc_context_t *raw_context = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(
      loomc_context_create(nullptr, loomc_allocator_system(), &raw_context)));
  Owner<loomc_context_t, loomc_context_release> context(raw_context,
                                                        loomc_context_release);
  loomc_workspace_t *raw_workspace = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(loomc_workspace_create(
      nullptr, loomc_allocator_system(), &raw_workspace)));
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      raw_workspace, loomc_workspace_release);
  const std::string text = R"loom(
command.def public @command() launch() { command.return }
func.def public @function() { func.return }
func.def inline @internal() { func.return }
kernel.def @kernel() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch() { kernel.return }
global.rodata.def public @data = bytes("00")
config.def @configuration = 1 : index
func.decl @external()
command.decl public @external_command() launch()
global.rodata.def @private_data = bytes("00")
global.rodata.decl @external_data
)loom";
  loomc_source_options_t options{};
  options.format = LOOMC_SOURCE_FORMAT_TEXT;
  options.storage = LOOMC_SOURCE_STORAGE_COPY;
  options.contents = loomc_make_byte_span(text.data(), text.size());
  loomc_source_t *raw_source = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(
      loomc_source_create(&options, loomc_allocator_system(), &raw_source)));
  Owner<loomc_source_t, loomc_source_release> source(raw_source,
                                                     loomc_source_release);
  loomc_module_t *raw_module = nullptr;
  loomc_result_t *raw_result = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(loomc_module_deserialize_from_source(
      context.get(), workspace.get(), source.get(), nullptr,
      loomc_allocator_system(), &raw_module, &raw_result)));
  Owner<loomc_result_t, loomc_result_release> parsed(raw_result,
                                                     loomc_result_release);
  ASSERT_TRUE(parsed && loomc_result_succeeded(parsed.get()));
  Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                     loomc_module_release);
  auto printed = [&]() {
    loomc_source_t *raw = nullptr;
    EXPECT_TRUE(loomc_status_is_ok(loomc_module_print_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw)));
    Owner<loomc_source_t, loomc_source_release> snapshot(raw,
                                                         loomc_source_release);
    const auto bytes = loomc_source_contents(snapshot.get());
    return std::string(reinterpret_cast<const char *>(bytes.data),
                       bytes.data_length);
  };
  const auto before = printed();
  loomc_link_index_builder_t *raw_builder = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(loomc_link_index_builder_allocate(
      context.get(), nullptr, loomc_allocator_system(), &raw_builder)));
  Owner<loomc_link_index_builder_t, loomc_link_index_builder_free> builder(
      raw_builder, loomc_link_index_builder_free);
  ASSERT_TRUE(loomc_status_is_ok(loomc_link_index_builder_add_module(
      builder.get(), module.get(), nullptr, nullptr)));
  loomc_link_index_t *raw_index = nullptr;
  raw_result = nullptr;
  ASSERT_TRUE(loomc_status_is_ok(
      loomc_link_index_builder_finish(builder.get(), &raw_index, &raw_result)));
  Owner<loomc_link_index_t, loomc_link_index_release> index(
      raw_index, loomc_link_index_release);
  Owner<loomc_result_t, loomc_result_release> indexed(raw_result,
                                                      loomc_result_release);
  ASSERT_TRUE(indexed && loomc_result_succeeded(indexed.get()));
  for (const char *root :
       {"command", "function", "kernel", "data", "configuration", "internal",
        "private_data", "external", "external_command", "external_data",
        "missing"}) {
    SCOPED_TRACE(root);
    loomc_link_index_symbol_t symbol{};
    const bool expected =
        loomc_link_index_lookup_global(
            index.get(), loomc_make_cstring_view(root), &symbol) &&
        (symbol.flags & LOOMC_LINK_SYMBOL_FLAG_CONCRETE_DEFINITION) &&
        !(symbol.flags & LOOMC_LINK_SYMBOL_FLAG_DECLARATION);
    const std::string name(root);
    if (name == "command" || name == "function" || name == "kernel" ||
        name == "data" || name == "configuration")
      EXPECT_TRUE(expected);
    if (name.rfind("external", 0) == 0 || name == "missing" ||
        name == "private_data")
      EXPECT_FALSE(expected);
    std::string error;
    EXPECT_EQ(
        RequireRootDefinitions(context.get(), module.get(), {root}, &error),
        expected);
    if (!expected)
      EXPECT_EQ(error,
                std::string("native LINK root has no concrete definition: ") +
                    root);
  }
  EXPECT_EQ(printed(), before);
}
} // namespace
} // namespace hrx::loom
