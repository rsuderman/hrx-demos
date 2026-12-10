// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#pragma once
#include "tools/model/model_descriptor.h"
#include <string>
#include <cstdint>
namespace hrx::loomify_gguf::testing {
// Exercise the production platform composition using the owning family's
// supported descriptor fixture; this is CPU materialization, not execution.
void CheckPlatformMaterialization(const model::ModelDescriptor &,
                                  std::string *materialized = nullptr,
                                  uint64_t prefill_capacity = 17);
void CheckPlatformMaterialization(const model::GgufCatalog &,
                                  std::string *materialized = nullptr,
                                  uint64_t prefill_capacity = 17);
} // namespace hrx::loomify_gguf::testing
