// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_LFM3_INTERNAL_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_LFM3_INTERNAL_H_
#include "lib/loomify/configuration.h"
namespace hrx::loomify_gguf::internal {
enum class Lfm3Execution { kCausalText, kD1Decision };
bool EmitLfm3Family(const model::ModelDescriptor &, const std::string &,
                    const ConfigurationSettings &, Lfm3Execution,
                    ConfigurationFacts *, std::string *);
} // namespace hrx::loomify_gguf::internal
#endif
