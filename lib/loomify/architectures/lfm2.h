// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_LFM2_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_LFM2_H_
#include "lib/loomify/configuration.h"
namespace hrx::loomify_gguf::internal {
bool EmitLfm2Backbone(const model::ModelDescriptor &, const std::string &,
                      const ConfigurationSettings &, ConfigurationFacts *,
                      std::string *);
}
#endif
