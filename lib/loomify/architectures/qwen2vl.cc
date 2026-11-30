// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
static_assert(std::string_view(kQwen2VlExecutionBackbone) == "qwen2");

bool EmitQwen2Vl(const model::ModelDescriptor &m, const std::string &asset,
                 const ConfigurationSettings &s, ConfigurationFacts *out,
                 std::string *error) {
  if (!ValidateTextOnlyVisionFacts(m, false, error))
    return false;
  return EmitQwen2Ordinary(m, asset, s, out, error, "qwen2vl");
}
} // namespace hrx::loomify_gguf::internal
