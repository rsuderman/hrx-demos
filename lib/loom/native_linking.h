// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOM_NATIVE_LINKING_H_
#define HRX_SOLUTIONS_LIB_LOOM_NATIVE_LINKING_H_

#include "loomc/module.h"
#include <string>
#include <vector>

namespace hrx::loom {

// Loads the explicit configuration and products, then performs strict native
// LINK. Returns an owning module; failure preserves *out. Concrete root
// definitions are checked separately, after any caller-owned normalization.
bool LinkConfiguredProducts(loomc_context_t *, loomc_workspace_t *,
                            const std::string &configuration,
                            const std::vector<std::string> &product_paths,
                            const std::vector<const char *> &roots,
                            loomc_module_t **out, std::string *error,
                            bool *resources_unavailable = nullptr,
                            bool *internal_error = nullptr);

// Requires each requested global root to have a concrete definition rather
// than only a declaration. Does not mutate or take ownership of the module.
bool RequireRootDefinitions(loomc_context_t *, const loomc_module_t *,
                            const std::vector<const char *> &roots,
                            std::string *error, bool *internal_error = nullptr);

} // namespace hrx::loom
#endif // HRX_SOLUTIONS_LIB_LOOM_NATIVE_LINKING_H_
