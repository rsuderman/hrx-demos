// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/linking.h"
#include "lib/loom/native_linking.h"
#include "lib/loomify/architectures.h"
#include "lib/loomify/platforms.h"
#include <algorithm>
#include <filesystem>
#include "lib/loomify/materialize_source.h"
#include "loomc/context.h"
#include "loomc/module_config.h"
#include "loomc/pass.h"
#include "loomc/source.h"
#include "loomc/workspace.h"
#include <map>
#include <memory>
namespace hrx::loomify_gguf {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
bool Status(loomc_status_t status, std::string *error,
            bool *internal_error = nullptr) {
  if (!loomc_status_is_ok(status) && internal_error)
    *internal_error = true;
  const bool ok = loomc_status_is_ok(status);
  if (!ok && error) {
    auto message = loomc_status_message(status);
    error->assign(message.data, message.size);
  }
  loomc_status_free(status);
  return ok;
}
bool Result(loomc_result_t *result, std::string *error) {
  if (result && loomc_result_succeeded(result))
    return true;
  if (error) {
    *error = "native Loom operation failed";
    if (result)
      for (size_t i = 0; i < loomc_result_diagnostic_count(result); ++i) {
        auto *d = loomc_result_diagnostic_at(result, i);
        error->append("\n").append(d->message.data, d->message.size);
      }
  }
  return false;
}
using Module = Owner<loomc_module_t, loomc_module_release>;
using Workspace = Owner<loomc_workspace_t, loomc_workspace_release>;
using PassProgram = Owner<loomc_pass_program_t, loomc_pass_program_release>;

PassProgram LoadMaterializationPass(loomc_context_t *context,
                                    loomc_workspace_t *workspace,
                                    std::string *error,
                                    bool *resources_unavailable,
                                    bool *internal_error) {
  PassProgram failed(nullptr, loomc_pass_program_release);
  loomc_result_t *raw_result = nullptr;
  Owner<loomc_result_t, loomc_result_release> result(nullptr,
                                                     loomc_result_release);
  const auto *pass_files = materialize_source_create();
  if (materialize_source_size() != 1) {
    if (resources_unavailable)
      *resources_unavailable = true;
    if (error)
      *error = "native materialization asset is missing";
    return failed;
  }

  loomc_source_options_t pass_source_options{};
  pass_source_options.format = LOOMC_SOURCE_FORMAT_TEXT;
  pass_source_options.identifier =
      loomc_make_cstring_view("loomify-numerical-passes.loom");
  pass_source_options.contents =
      loomc_make_byte_span(pass_files[0].data, pass_files[0].size);
  pass_source_options.storage = LOOMC_SOURCE_STORAGE_COPY;
  loomc_source_t *raw_pass_source = nullptr;
  if (!Status(loomc_source_create(&pass_source_options,
                                  loomc_allocator_system(), &raw_pass_source),
              error, internal_error))
    return failed;
  Owner<loomc_source_t, loomc_source_release> pass_source(raw_pass_source,
                                                          loomc_source_release);
  loomc_module_t *raw_pass_module = nullptr;
  raw_result = nullptr;
  auto status = loomc_module_deserialize_from_source(
      context, workspace, pass_source.get(), nullptr, loomc_allocator_system(),
      &raw_pass_module, &raw_result);
  Owner<loomc_module_t, loomc_module_release> pass_module(raw_pass_module,
                                                          loomc_module_release);
  result.reset(raw_result);
  if (!Status(status, error, internal_error) || !Result(result.get(), error))
    return failed;
  loomc_pass_program_t *raw_passes = nullptr;
  raw_result = nullptr;
  status = loomc_pass_program_create_from_module_symbol(
      pass_module.get(), loomc_make_cstring_view("materialize"), nullptr,
      loomc_allocator_system(), &raw_passes, &raw_result);
  Owner<loomc_pass_program_t, loomc_pass_program_release> passes(
      raw_passes, loomc_pass_program_release);
  result.reset(raw_result);
  if (!Status(status, error, internal_error) || !Result(result.get(), error))
    return failed;
  return passes;
}

bool Materialize(loomc_pass_program_t *passes, loomc_workspace_t *workspace,
                 loomc_module_t *module, std::string *error,
                 bool *internal_error) {
  loomc_result_t *raw_result = nullptr;
  auto status = loomc_pass_program_run(passes, workspace, module, nullptr,
                                       loomc_allocator_system(), &raw_result);
  Owner<loomc_result_t, loomc_result_release> result(raw_result,
                                                     loomc_result_release);
  return Status(status, error, internal_error) && Result(result.get(), error);
}

Workspace CreateWorkspace(std::string *error, bool *internal_error = nullptr) {
  loomc_workspace_t *raw = nullptr;
  const bool ok =
      Status(loomc_workspace_create(nullptr, loomc_allocator_system(), &raw),
             error, internal_error);
  Workspace workspace(raw, loomc_workspace_release);
  if (!ok)
    workspace.reset();
  return workspace;
}
std::string PrefillForwarders(const char *prefill,
                              const std::vector<const char *> &buckets) {
  constexpr std::string_view signature =
      "() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, "
      "%rows: buffer, %state: buffer, %input_ids: buffer, %output_ids: buffer)";
  std::string source = "command.decl public @";
  source.append(prefill).append(signature).append("\n");
  for (const auto *bucket : buckets) {
    source.append("command.def public @").append(bucket).append(signature);
    source.append(" {\n  command.launch @").append(prefill);
    source.append(
        "(%parameters, %residual, %epoch, %rows, %state, %input_ids, %output_ids)"
        " : (buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
        "\n  command.return\n}\n");
  }
  return source;
}

bool HasGeneratedPrefillRoots(loomc_module_t *provider, const char *prefill,
                              const std::vector<ShapeBucket> &buckets) {
  // Caller-provided library roots may contain a modified product. Only elide
  // the exact generated forwarding bodies, including their launch ABI.
  loomc_module_serialize_options_t options{};
  options.top_level_dialect = loomc_make_cstring_view("command");
  loomc_source_t *raw = nullptr;
  const auto status = loomc_module_print_text_to_source(
      provider, &options, loomc_allocator_system(), &raw);
  Owner<loomc_source_t, loomc_source_release> printed(raw,
                                                      loomc_source_release);
  if (!Status(status, nullptr) || !printed)
    return false;
  const auto bytes = loomc_source_contents(printed.get());
  const std::string_view source(reinterpret_cast<const char *>(bytes.data),
                                bytes.data_length);
  constexpr std::string_view buffers =
      " : [index](buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
      "\n  command.return\n}";
  constexpr std::string_view header =
      "() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, ";
  std::string full = std::string("command.def public @") + prefill;
  full.append(header)
      .append(
          "%rows: buffer, %state: buffer, %input_ids: buffer, %output_ids: buffer) {\n"
          "  %tokens = config.get @loomify.serving.token_capacity : index\n"
          "  command.launch @loomify.qwen.epoch[%tokens](%parameters, %residual, "
          "%epoch, %rows, %state, %input_ids, %output_ids)")
      .append(buffers);
  if (source.find(full) == std::string_view::npos)
    return false;
  for (const auto &bucket : buckets) {
    std::string expected = std::string("command.def public @") + bucket.root;
    expected.append(header)
        .append(
            "%map: buffer, %cache: buffer, %input_ids: buffer, %output_ids: buffer) {\n"
            "  %capacity = config.get @loomify.serving.token_capacity : index\n"
            "  %bucket = index.constant ")
        .append(std::to_string(bucket.rows))
        .append(
            " : index\n  %bounded = index.cmp ult, %bucket, %capacity : index\n"
            "  %rows = scf.select %bounded, %bucket, %capacity : index\n"
            "  command.launch @loomify.qwen.epoch[%rows](%parameters, %residual, "
            "%epoch, %map, %cache, %input_ids, %output_ids)")
        .append(buffers);
    if (source.find(expected) == std::string_view::npos)
      return false;
  }
  return true;
}
} // namespace

bool LinkNumericalProducts(loomc_context_t *context,
                           loomc_workspace_t *workspace,
                           const std::string &library_root,
                           const std::string &configuration,
                           const ArchitectureFiles &architecture,
                           const PlatformFiles &platform, loomc_module_t **out,
                           std::string *error, bool retain_source_identity,
                           bool *resources_unavailable, bool *internal_error,
                           const hrx::loom::LateConfiguration &late,
                           uint64_t prefill_capacity, bool qwen3_full_flash2) {
  const auto fail = [&](const char *reason) {
    if (error)
      *error = std::string("numerical composition for ") + architecture.family +
               " on " + platform.selector + ": " + reason;
    return false;
  };
  if (library_root.empty() || !architecture.implementation || !platform.targets)
    return fail("missing numerical product or library root");
  std::vector<std::string> paths;
  const auto append = [&](const char *product) {
    const auto path = (std::filesystem::path(library_root) / product).string();
    if (std::find(paths.begin(), paths.end(), path) == paths.end())
      paths.push_back(path);
  };
  append(architecture.implementation);
  append(platform.targets);
  std::vector<std::string_view> visited;
  for (const auto *product : platform.products) {
    if (!product || !*product)
      return fail("empty platform product");
    if (std::find(visited.begin(), visited.end(), product) != visited.end())
      return fail("duplicate platform product");
    visited.push_back(product);
    append(product);
  }
  // Native LINK owns actual symbols/types/predicates. Selection metadata is not
  // a verifier for arbitrary provider IR; loading every selected input is
  // required.
  auto roots = architecture.roots;
  if (retain_source_identity)
    roots.push_back("loomify.source_identity");
  std::vector<ShapeBucket> aliases;
  if (prefill_capacity) {
    for (const auto &bucket : architecture.clamped_prefill_buckets)
      if (bucket.rows >= prefill_capacity)
        aliases.push_back(bucket);
  }
  const bool exact_gfx1151 =
      std::string_view(platform.selector) == "amdgpu:gfx1151";
  if (aliases.empty() && !exact_gfx1151)
    return LinkConfiguredProducts(context, workspace, configuration, paths,
                                  roots, true, out, error,
                                  resources_unavailable, internal_error, late);

  loomc_module_t *raw_provider = nullptr;
  if (!hrx::loom::ReadLinkProduct(context, workspace, paths.front(),
                                  &raw_provider, error, resources_unavailable,
                                  internal_error))
    return false;
  Module provider(raw_provider, loomc_module_release);
  if (exact_gfx1151) {
    // Apply schedule bindings before native LINK and materialization can
    // consume their defaults. Other architectures retain the shared fallback.
    const bool qwen3_projection_schedule =
        std::string_view(architecture.family) == "qwen3" &&
        (prefill_capacity == 4 || prefill_capacity == 8 ||
         prefill_capacity == 128);
    const char *projection_binding =
        prefill_capacity == 4 ? "llm.platform.projection.split_q8_t4"
        : prefill_capacity == 8
            ? "llm.platform.projection.split_q8_t8"
            : "llm.platform.projection.q4_0_attention_residual";
    const auto family = std::string_view(architecture.family);
    std::vector<loomc_config_binding_t> bindings = {
        {loomc_make_cstring_view(
             "llm.platform.normalization.flat_scaled_f16_prefill"),
         loomc_make_cstring_view("1")}};
    bindings.push_back(
        {loomc_make_cstring_view(
             "llm.platform.projection.cooperative_raw_singleton"),
         loomc_make_cstring_view("1")});
    if (prefill_capacity == 512)
      bindings.push_back({loomc_make_cstring_view(
                              "llm.platform.projection.checked_gated_prefill"),
                          loomc_make_cstring_view("1")});
    if (prefill_capacity == 512)
      bindings.push_back(
          {loomc_make_cstring_view(
               "llm.platform.projection.donor_q4_prefill_shapes"),
           loomc_make_cstring_view("1")});
    bindings.push_back(
        {loomc_make_cstring_view("llm.platform.attention.paged16.enabled"),
         loomc_make_cstring_view("1")});
    bindings.push_back(
        {loomc_make_cstring_view("llm.platform.projection.singleton_qkv"),
         loomc_make_cstring_view("1")});
    if (family == "gemma4") {
      bindings.push_back({loomc_make_cstring_view(
                              "llm.platform.projection.gemma4_singleton_gemv"),
                          loomc_make_cstring_view("1")});
      bindings.push_back(
          {loomc_make_cstring_view("llm.platform.projection.raw_bulk_prefill"),
           loomc_make_cstring_view("1")});
    }
    if (qwen3_projection_schedule)
      bindings.push_back({loomc_make_cstring_view(projection_binding),
                          loomc_make_cstring_view("1")});
    if (prefill_capacity == 512 && (family == "llama" || family == "qwen2")) {
      bindings.push_back(
          {loomc_make_cstring_view(
               family == "llama" ? "llm.platform.attention.llama_full_flash2"
                                 : "llm.platform.attention.qwen2_full_flash2"),
           loomc_make_cstring_view("1")});
      bindings.push_back(
          {loomc_make_cstring_view("llm.platform.projection.donor_swiglu_m256"),
           loomc_make_cstring_view("1")});
      bindings.push_back(
          {loomc_make_cstring_view("llm.platform.projection.donor_q6_m256"),
           loomc_make_cstring_view("1")});
    }
    if (family == "llama")
      bindings.push_back(
          {loomc_make_cstring_view("llm.platform.attention.llama_short_split"),
           loomc_make_cstring_view("1")});
    if (prefill_capacity == 512 && family == "llama") {
      bindings.push_back(
          {loomc_make_cstring_view(
               "llm.platform.attention.llama_direct_value_cache"),
           loomc_make_cstring_view("1")});
      bindings.push_back(
          {loomc_make_cstring_view("llm.platform.attention.llama_fused_rope"),
           loomc_make_cstring_view("1")});
      bindings.push_back({loomc_make_cstring_view(
                              "llm.platform.projection.donor_q4_down_m256"),
                          loomc_make_cstring_view("1")});
      bindings.push_back({loomc_make_cstring_view(
                              "llm.platform.projection.donor_q4_plain_m256"),
                          loomc_make_cstring_view("1")});
    }
    if (prefill_capacity == 512 && family == "qwen3")
      bindings.push_back(
          {loomc_make_cstring_view(
               "llm.platform.projection.donor_swiglu_m256_k4096_n12288"),
           loomc_make_cstring_view("1")});
    if (prefill_capacity == 512 && qwen3_full_flash2)
      bindings.push_back({loomc_make_cstring_view(
                              "llm.platform.attention.qwen3_full_flash2_gqa4"),
                          loomc_make_cstring_view("1")});
    loomc_module_config_options_t options{};
    options.config.bindings = bindings.data();
    options.config.binding_count = bindings.size();
    loomc_result_t *raw_result = nullptr;
    const auto status =
        loomc_module_apply_config(provider.get(), workspace, &options,
                                  loomc_allocator_system(), &raw_result);
    Owner<loomc_result_t, loomc_result_release> result(raw_result,
                                                       loomc_result_release);
    if (!Status(status, error, internal_error) || !Result(result.get(), error))
      return false;
  }
  if (aliases.empty() ||
      !HasGeneratedPrefillRoots(provider.get(), roots.front(), aliases))
    return LinkConfiguredProducts(
        context, workspace, configuration, paths, roots, true, out, error,
        resources_unavailable, internal_error, late, provider.get());

  // A clamped bucket executes exactly the full-prefill body. Attach its
  // public wrapper after the mandatory command inlining and specialization.
  auto materialized_roots = roots;
  std::vector<const char *> alias_roots;
  for (const auto &alias : aliases) {
    alias_roots.push_back(alias.root);
    materialized_roots.erase(std::remove_if(materialized_roots.begin(),
                                            materialized_roots.end(),
                                            [alias](std::string_view name) {
                                              return name == alias.root;
                                            }),
                             materialized_roots.end());
  }
  loomc_module_t *raw_materialized = nullptr;
  if (!LinkConfiguredProducts(context, workspace, configuration, paths,
                              materialized_roots, true, &raw_materialized,
                              error, resources_unavailable, internal_error,
                              late, provider.get()))
    return false;
  Module materialized(raw_materialized, loomc_module_release);
  loomc_module_t *raw_linked = nullptr;
  if (!hrx::loom::LinkAdditionalSource(
          context, workspace, materialized.get(), "loomify-prefill-roots.loom",
          PrefillForwarders(roots.front(), alias_roots), roots, late,
          &raw_linked, error, internal_error))
    return false;
  Module linked(raw_linked, loomc_module_release);
  if (!hrx::loom::RequireRootDefinitions(context, linked.get(), roots, error,
                                         internal_error))
    return false;
  *out = linked.release();
  return true;
}
bool LinkConfiguredProducts(loomc_context_t *context,
                            loomc_workspace_t *workspace,
                            const std::string &configuration,
                            const std::vector<std::string> &product_paths,
                            const std::vector<const char *> &roots,
                            bool normalize_numerical, loomc_module_t **out,
                            std::string *error, bool *resources_unavailable,
                            bool *internal_error,
                            const hrx::loom::LateConfiguration &late,
                            loomc_module_t *first_product) {
  if (!context || !workspace || !out || roots.empty()) {
    if (error)
      *error = "native link requires context, workspace, roots and output";
    return false;
  }
  loomc_module_t *raw_linked = nullptr;
  if (!hrx::loom::LinkConfiguredProducts(
          context, workspace, configuration, product_paths, roots, &raw_linked,
          error, resources_unavailable, internal_error, late, first_product))
    return false;
  Owner<loomc_module_t, loomc_module_release> linked(raw_linked,
                                                     loomc_module_release);
  if (normalize_numerical) {
    // Instantiate authoring templates before validating final operation
    // predicates and concrete roots.
    auto passes = LoadMaterializationPass(
        context, workspace, error, resources_unavailable, internal_error);
    if (!passes || !Materialize(passes.get(), workspace, linked.get(), error,
                                internal_error))
      return false;
  }
  if (!late.empty() &&
      !hrx::loom::ValidateLateConfiguration(context, workspace, linked.get(),
                                            late, error, internal_error))
    return false;
  if (!hrx::loom::RequireRootDefinitions(context, linked.get(), roots, error,
                                         internal_error))
    return false;
  *out = linked.release();
  if (error)
    error->clear();
  return true;
}

struct PreparedNumericalLinker::State {
  Owner<loomc_context_t, loomc_context_release> context{nullptr,
                                                        loomc_context_release};
  Owner<loomc_linker_t, loomc_linker_release> linker{nullptr,
                                                     loomc_linker_release};
  PassProgram materialize{nullptr, loomc_pass_program_release};
  std::map<std::string, Module> providers;
};

PreparedNumericalLinker::PreparedNumericalLinker(std::unique_ptr<State> state)
    : state_(std::move(state)) {}
PreparedNumericalLinker::~PreparedNumericalLinker() = default;

std::unique_ptr<PreparedNumericalLinker>
PreparedNumericalLinker::Create(loomc_target_environment_t *environment,
                                std::string *error) {
  auto state = std::make_unique<State>();
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *raw_context = nullptr;
  if (!Status(loomc_context_create(&options, loomc_allocator_system(),
                                   &raw_context),
              error))
    return nullptr;
  state->context.reset(raw_context);
  loomc_linker_t *raw_linker = nullptr;
  if (!Status(loomc_linker_create(state->context.get(), nullptr,
                                  loomc_allocator_system(), &raw_linker),
              error))
    return nullptr;
  state->linker.reset(raw_linker);
  auto workspace = CreateWorkspace(error);
  if (!workspace)
    return nullptr;
  state->materialize = LoadMaterializationPass(
      state->context.get(), workspace.get(), error, nullptr, nullptr);
  if (!state->materialize)
    return nullptr;
  return std::unique_ptr<PreparedNumericalLinker>(
      new PreparedNumericalLinker(std::move(state)));
}

bool PreparedNumericalLinker::Prepare(
    const std::vector<std::string> &product_paths, std::string *error) {
  for (const auto &path : product_paths) {
    if (state_->providers.count(path))
      continue;
    auto workspace = CreateWorkspace(error);
    if (!workspace)
      return false;
    loomc_module_t *raw_module = nullptr;
    if (!hrx::loom::ReadLinkProduct(state_->context.get(), workspace.get(),
                                    path, &raw_module, error, nullptr, nullptr))
      return false;
    state_->providers.emplace(path, Module(raw_module, loomc_module_release));
  }
  return true;
}

bool PreparedNumericalLinker::Link(
    const std::string &configuration,
    const std::vector<std::string> &product_paths,
    const std::vector<const char *> &roots, loomc_module_t **out,
    std::string *error, bool *internal_error) {
  if (internal_error)
    *internal_error = false;
  if (!out || roots.empty()) {
    if (internal_error)
      *internal_error = true;
    if (error)
      *error = "native link requires roots and output";
    return false;
  }
  std::vector<loomc_link_module_provider_t> providers;
  providers.reserve(product_paths.size());
  for (const auto &path : product_paths) {
    const auto entry = state_->providers.find(path);
    if (entry == state_->providers.end()) {
      if (internal_error)
        *internal_error = true;
      if (error)
        *error = "unprepared numerical provider: " + path;
      return false;
    }
    providers.push_back({entry->second.get(),
                         loomc_make_cstring_view(entry->first.c_str()),
                         LOOMC_LINK_PROVIDER_ROLE_INPUT});
  }
  auto workspace = CreateWorkspace(error, internal_error);
  if (!workspace)
    return false;
  loomc_module_t *raw_module = nullptr;
  // An index containing INPUT providers cannot be combined with the fresh
  // configuration INPUT. Pass the cached immutable modules directly.
  if (!hrx::loom::LinkPreparedProducts(
          state_->context.get(), state_->linker.get(), workspace.get(), nullptr,
          providers, configuration, roots, &raw_module, error, internal_error))
    return false;
  Module module(raw_module, loomc_module_release);
  if (!Materialize(state_->materialize.get(), workspace.get(), module.get(),
                   error, internal_error) ||
      !hrx::loom::RequireRootDefinitions(state_->context.get(), module.get(),
                                         roots, error, internal_error))
    return false;
  *out = module.release();
  if (error)
    error->clear();
  return true;
}

} // namespace hrx::loomify_gguf
