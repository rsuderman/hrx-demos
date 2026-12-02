// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#pragma once
#include "tools/model/model_descriptor.h"
#include <string>
namespace hrx::loomify_gguf::testing {
// Exercise the production platform composition using the owning family's
// supported descriptor fixture; this is CPU materialization, not execution.
void CheckPlatformMaterialization(const model::ModelDescriptor &,
                                  std::string *materialized = nullptr);
void CheckPlatformMaterialization(const model::GgufCatalog &,
                                  std::string *materialized = nullptr);
} // namespace hrx::loomify_gguf::testing
