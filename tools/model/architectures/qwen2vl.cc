// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
void LoadQwen2Vl(const Loader &l, ModelDescriptor &m) {
  l.Unsupported("attention.sliding_window");
  ReadDecoderDimensions(l, m);
  ReadRope(l, m, l.Real("rope.freq_base", 10000));
  ReadVisionLanguageTextFacts(l, m, false);
  if (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear")
    l.Fail("unsupported text-only VL rotary scaling");
  RejectHeadNorms(l, "Qwen2VL");
  BindGlobals(l, m);
  BindQwen2AttentionLayers(l, m);
}
} // namespace
const ModelArchitecture kQwen2VlArchitecture{"qwen2vl", LoadQwen2Vl,
                                             Qwen2TensorSuffix};
} // namespace hrx::model::internal
