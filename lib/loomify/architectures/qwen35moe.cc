// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitQwen(const model::ModelDescriptor &, const std::string &,
              const ConfigurationSettings &, ConfigurationFacts *,
              std::string *);
bool EmitQwen35Moe(const model::ModelDescriptor &m, const std::string &asset,
                   const ConfigurationSettings &settings,
                   ConfigurationFacts *out, std::string *error) {
  return EmitQwen(m, asset, settings, out, error);
}
} // namespace hrx::loomify_gguf::internal
