// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/assembly_registry.h"
#include "tools/model/model_descriptor_internal.h"
#include <cmath>
namespace hrx::model::internal {
namespace {
const char *D1TensorSuffix(std::string_view role, bool is_layer) {
  const auto *spec = FindArchitectureSpec("lfm3");
  return DecoderTensorSuffix(role, is_layer, spec->attention, spec);
}
void LoadD1(const Loader &l, ModelDescriptor &m) {
  const auto *type = l.Field("decision.type");
  const auto *value = type ? std::get_if<std::string>(&type->scalar) : nullptr;
  if (l.catalog.architecture != "lfm3" || !type || type->source_type != 8 ||
      !value || *value != "lfm3-d1")
    l.Fail("unsupported LFM3 decision type");
  DecisionDescriptor decision;
  decision.type = *value;
  auto temperature = [&](const char *key) {
    const auto *field = l.Field(key);
    if (!field)
      l.Fail(std::string("missing D1 temperature: ") + key);
    const auto result = l.Real(key);
    if (!std::isfinite(result) || result <= 0)
      l.Fail(std::string("invalid D1 temperature: ") + key);
    return result;
  };
  decision.noul_temperature = temperature("decision.temperature.noul");
  decision.choice_temperature = temperature("decision.temperature.choice");
  decision.score_temperature = temperature("decision.temperature.score");
  m.family = "lfm3-d1";
  m.decision = std::move(decision);
  ReadArchitecture(l, m, *FindArchitectureSpec("lfm3"),
                   DecoderCausality::kNoncausal);
}
} // namespace
const ModelArchitecture kD1Architecture{"lfm3-d1", LoadD1, D1TensorSuffix};
} // namespace hrx::model::internal
