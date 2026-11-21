// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *SmolLm3TensorSuffix(std::string_view role, bool is_layer) {
  return is_layer && role == "post_norm" ? "ffn_norm.weight" : nullptr;
}
void LoadSmolLm3(const Loader &l, ModelDescriptor &m) {
  RejectHeadNorms(l, "SmolLM3");
  l.Unsupported("attention.sliding_window");
  ReadDecoderDimensions(l, m);
  if (m.rope.width != m.key_head_width)
    l.Fail("invalid RoPE width");
  ReadRope(l, m, l.Real("rope.freq_base", 10000));
  if (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear")
    l.Fail("unsupported SmolLM3 RoPE scaling");
  BindGlobals(l, m);
  for (auto &d : m.layers) {
    d.attention_ordinal = d.index;
    l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "post_norm", {m.embedding_width}, d.index);
    BindFeedForward(l, m, d);
    BindAttention(l, m, d, Product(m.key_head_width, d.query_heads));
  }
}
} // namespace
const ModelArchitecture kSmolLm3Architecture{"smollm3", LoadSmolLm3,
                                             SmolLm3TensorSuffix};
} // namespace hrx::model::internal
