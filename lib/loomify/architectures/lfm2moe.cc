// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/lfm2.h"
#include "lib/loomify/assembly_registry.h"
#include "lib/loomify/configuration_internal.h"
namespace hrx::loomify_gguf::internal {
static_assert(std::string_view(kLfm2MoeModelCommandFamily) == "lfm2");

bool EmitLfm2Moe(const model::ModelDescriptor &m, const std::string &asset,
                 const ConfigurationSettings &s, ConfigurationFacts *out,
                 std::string *error) {
  if (m.family != "lfm2moe")
    return Fail(error, "invalid LFM2MoE family");
  return EmitLfm2Backbone(m, asset, s, out, error);
}
} // namespace hrx::loomify_gguf::internal
