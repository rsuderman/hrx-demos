// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_QWEN4EXP_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_QWEN4EXP_H_
#include "lib/loomify/configuration.h"
namespace hrx::loomify_gguf {
// Unregistered ordinary numerical configuration, including native state layout.
// Does not register a model or emit its operation order.
// Requires semantic admission and explicit primary-header vocabulary
// resolution. Failure preserves output. No file I/O, native module or kernel
// invocation.
bool EmitQwen4ExpConfiguration(const model::ModelDescriptor &,
                               const std::string &,
                               const ConfigurationSettings &,
                               ConfigurationFacts *, std::string *);
} // namespace hrx::loomify_gguf
#endif
