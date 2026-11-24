// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/linking.h"
#include "lib/loom/native_linking.h"
#include "lib/loomify/architectures.h"
#include "lib/loomify/platforms.h"
#include <algorithm>
#include <filesystem>
#include "lib/loomify/materialize_source.h"
#include "loomc/pass.h"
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
} // namespace
bool LinkNumericalProducts(loomc_context_t *context,
                           loomc_workspace_t *workspace,
                           const std::string &library_root,
                           const std::string &configuration,
                           const ArchitectureFiles &architecture,
                           const PlatformFiles &platform, loomc_module_t **out,
                           std::string *error, bool retain_source_identity,
                           bool *resources_unavailable, bool *internal_error,
                           const hrx::loom::LateConfiguration &late) {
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
  std::vector<RequiredOperation> visited;
  for (const auto required : architecture.required_operations) {
    if (std::find(visited.begin(), visited.end(), required) != visited.end())
      return fail("duplicate required operation");
    visited.push_back(required);
    const char *product = nullptr;
    for (const auto &implementation : platform.implementations) {
      if (implementation.operation != required)
        continue;
      if (product)
        return fail("duplicate platform operation implementation");
      if (!implementation.product || !*implementation.product)
        return fail("empty platform operation product");
      product = implementation.product;
    }
    if (!product)
      return fail("missing platform operation implementation");
    append(product);
  }
  // Native LINK owns actual symbols/types/predicates. Selection metadata is not
  // a verifier for arbitrary provider IR; loading every selected input is
  // required.
  auto roots = architecture.roots;
  if (retain_source_identity)
    roots.push_back("loomify.source_identity");
  return LinkConfiguredProducts(context, workspace, configuration, paths, roots,
                                true, out, error, resources_unavailable,
                                internal_error, late);
}
bool LinkConfiguredProducts(loomc_context_t *context,
                            loomc_workspace_t *workspace,
                            const std::string &configuration,
                            const std::vector<std::string> &product_paths,
                            const std::vector<const char *> &roots,
                            bool normalize_numerical, loomc_module_t **out,
                            std::string *error, bool *resources_unavailable,
                            bool *internal_error,
                            const hrx::loom::LateConfiguration &late) {
  if (!context || !workspace || !out || roots.empty()) {
    if (error)
      *error = "native link requires context, workspace, roots and output";
    return false;
  }
  loomc_module_t *raw_linked = nullptr;
  if (!hrx::loom::LinkConfiguredProducts(
          context, workspace, configuration, product_paths, roots, &raw_linked,
          error, resources_unavailable, internal_error, late))
    return false;
  Owner<loomc_module_t, loomc_module_release> linked(raw_linked,
                                                     loomc_module_release);
  loomc_result_t *raw_result = nullptr;
  Owner<loomc_result_t, loomc_result_release> result(nullptr,
                                                     loomc_result_release);
  loomc_status_t status;
  if (normalize_numerical) {
    // Instantiate nested authoring templates to a native fixed point before
    // enforcing final operation predicates. Ordinary DCE must follow selection:
    // template providers remain needed while family applications are pending.
    const auto *pass_files = materialize_source_create();
    if (materialize_source_size() != 1) {
      if (resources_unavailable)
        *resources_unavailable = true;
      if (error)
        *error = "native materialization asset is missing";
      return false;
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
      return false;
    Owner<loomc_source_t, loomc_source_release> pass_source(
        raw_pass_source, loomc_source_release);
    loomc_module_t *raw_pass_module = nullptr;
    raw_result = nullptr;
    status = loomc_module_deserialize_from_source(
        context, workspace, pass_source.get(), nullptr,
        loomc_allocator_system(), &raw_pass_module, &raw_result);
    Owner<loomc_module_t, loomc_module_release> pass_module(
        raw_pass_module, loomc_module_release);
    result.reset(raw_result);
    if (!Status(status, error, internal_error) || !Result(result.get(), error))
      return false;
    loomc_pass_program_t *raw_passes = nullptr;
    raw_result = nullptr;
    status = loomc_pass_program_create_from_module_symbol(
        pass_module.get(), loomc_make_cstring_view("materialize"), nullptr,
        loomc_allocator_system(), &raw_passes, &raw_result);
    Owner<loomc_pass_program_t, loomc_pass_program_release> passes(
        raw_passes, loomc_pass_program_release);
    result.reset(raw_result);
    if (!Status(status, error, internal_error) || !Result(result.get(), error))
      return false;
    raw_result = nullptr;
    status =
        loomc_pass_program_run(passes.get(), workspace, linked.get(), nullptr,
                               loomc_allocator_system(), &raw_result);
    result.reset(raw_result);
    if (!Status(status, error, internal_error) || !Result(result.get(), error))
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
} // namespace hrx::loomify_gguf
