// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT

#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PUBLIC_BUILDER_TEST_SUPPORT_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PUBLIC_BUILDER_TEST_SUPPORT_H_

#include "loomc/loomc.h"

namespace hrx::loomify_gguf::testing {

bool Ok(loomc_status_t status);
bool CreateContext(loomc_context_t **context);
void RunRealModuleLifecycle(const char *asset_environment,
                            const char *expected_family,
                            const char *scratch_name);

} // namespace hrx::loomify_gguf::testing

#endif // HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_PUBLIC_BUILDER_TEST_SUPPORT_H_
