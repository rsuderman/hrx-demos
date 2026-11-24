// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_INKLING2_LOOP_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_INKLING2_LOOP_H_
#include "lib/loomify/configuration.h"
namespace hrx::loomify_gguf::internal {
bool EmitInkling2Loop(const model::ModelDescriptor &, const std::string &asset,
                      const ConfigurationSettings &, ConfigurationFacts *,
                      std::string *error);
} // namespace hrx::loomify_gguf::internal
#endif
