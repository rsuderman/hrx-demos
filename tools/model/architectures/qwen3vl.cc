// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
void LoadQwen3Vl(const Loader &l, ModelDescriptor &m) {
  l.Unsupported("attention.sliding_window");
  ReadDecoderDimensions(l, m);
  ReadRope(l, m, l.Real("rope.freq_base", 10000));
  ReadVisionLanguageTextFacts(l, m, true);
  if (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear")
    l.Fail("unsupported text-only VL rotary scaling");

  BindGlobals(l, m);
  BindQwen3AttentionLayers(l, m);
  for (auto &d : m.layers)
    BindFeedForward(l, m, d);
}
} // namespace
const ModelArchitecture kQwen3VlArchitecture{"qwen3vl", LoadQwen3Vl,
                                             Qwen3TensorSuffix};
} // namespace hrx::model::internal
