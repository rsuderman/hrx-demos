// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOM_NATIVE_LINKING_H_
#define HRX_SOLUTIONS_LIB_LOOM_NATIVE_LINKING_H_

#include "loomc/link.h"
#include "loomc/target.h"
#include <string>
#include <vector>
#include <utility>

namespace hrx::loom {

using LateConfiguration = std::vector<std::pair<std::string, std::string>>;
// Validate the finite late declarations and strict resolution on a disposable
// clone, leaving the relocatable module untouched.
bool ValidateLateConfiguration(loomc_context_t *, loomc_workspace_t *,
                               loomc_module_t *, const LateConfiguration &,
                               std::string *, bool *internal_error = nullptr);

// Loads the explicit configuration and products, then performs strict native
// LINK. Returns an owning module; failure preserves *out. Concrete root
// definitions are checked separately, after any caller-owned normalization.
bool LinkConfiguredProducts(loomc_context_t *, loomc_workspace_t *,
                            const std::string &configuration,
                            const std::vector<std::string> &product_paths,
                            const std::vector<const char *> &roots,
                            loomc_module_t **out, std::string *error,
                            bool *resources_unavailable = nullptr,
                            bool *internal_error = nullptr,
                            const LateConfiguration &late = {},
                            loomc_module_t *first_product = nullptr);

// Loads an explicit helper product. The caller owns the returned module.
bool ReadLinkProduct(loomc_context_t *, loomc_workspace_t *,
                     const std::string &path, loomc_module_t **out,
                     std::string *error, bool *resources_unavailable,
                     bool *internal_error);

// Builds a frozen library index from immutable, already parsed helpers.
bool IndexLinkProducts(loomc_context_t *,
                       const std::vector<loomc_link_module_provider_t> &helpers,
                       loomc_link_index_t **out, std::string *error,
                       bool *internal_error);

// Links a fresh source against cached primary helpers or a frozen library
// index. The context, linker, helpers and index must have the same context.
bool LinkPreparedProducts(
    loomc_context_t *, loomc_linker_t *, loomc_workspace_t *,
    loomc_link_index_t *,
    const std::vector<loomc_link_module_provider_t> &primary_helpers,
    const std::string &configuration, const std::vector<const char *> &roots,
    loomc_module_t **out, std::string *error, bool *internal_error,
    const loomc_target_specialization_options_t *targets = nullptr);

// Adds generated source to an existing linked module without materializing
// either input again. The distinct source name preserves both source tables.
bool LinkAdditionalSource(loomc_context_t *, loomc_workspace_t *,
                          loomc_module_t *module, const char *source_name,
                          const std::string &source,
                          const std::vector<const char *> &roots,
                          const LateConfiguration &, loomc_module_t **out,
                          std::string *error, bool *internal_error);

// Requires each requested global root to have a concrete definition rather
// than only a declaration. Does not rewrite or take ownership of the module;
// requires exclusive access while the native verifier populates its caches.
bool RequireRootDefinitions(loomc_context_t *, const loomc_module_t *,
                            const std::vector<const char *> &roots,
                            std::string *error, bool *internal_error = nullptr);

} // namespace hrx::loom
#endif // HRX_SOLUTIONS_LIB_LOOM_NATIVE_LINKING_H_
