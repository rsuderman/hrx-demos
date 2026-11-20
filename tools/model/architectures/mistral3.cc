// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *Mistral3TensorSuffix(std::string_view role, bool layer) {
  return layer && role == "post_norm" ? "ffn_norm.weight" : nullptr;
}
void LoadMistral3(const Loader &l, ModelDescriptor &m) {
  RejectHeadNorms(l, "Ministral3");
  l.Unsupported("attention.sliding_window");
  ReadDecoderDimensions(l, m);
  ReadRope(l, m, l.Real("rope.freq_base", 1000000));
  m.attention_temperature_scale =
      l.Real("attention.temperature_scale", 0, false);
  if (m.attention_temperature_scale < 0)
    l.Fail("negative Ministral3 attention temperature scale");
  for (const auto &t : l.catalog.tensors)
    if (t.name.find("rope_freqs") != std::string::npos ||
        t.name.find("rope_factors") != std::string::npos)
      l.Fail("unsupported Ministral3 rotary factor tensor: " + t.name);
  BindGlobals(l, m);
  for (auto &d : m.layers) {
    d.attention_ordinal = d.index;
    l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "post_norm", {m.embedding_width}, d.index);
    BindAttention(l, m, d, Product(m.key_head_width, d.query_heads));
    BindFeedForward(l, m, d);
  }
}
} // namespace
const ModelArchitecture kMistral3Architecture{"mistral3", LoadMistral3,
                                              Mistral3TensorSuffix};
} // namespace hrx::model::internal
