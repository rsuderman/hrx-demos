// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *Phi3TensorSuffix(std::string_view role, bool layer) {
  if (!layer) {
    if (role == "rope_factors_short")
      return "rope_factors_short.weight";
    if (role == "rope_factors_long")
      return "rope_factors_long.weight";
    return nullptr;
  }
  if (role == "post_norm")
    return "ffn_norm.weight";
  if (role == "qkv")
    return "attn_qkv.weight";
  if (role == "gate_up")
    return "ffn_up.weight";
  return nullptr;
}
void LoadPhi3(const Loader &l, ModelDescriptor &m) {
  RejectHeadNorms(l, "Phi3");
  ReadDecoderDimensions(l, m);
  m.rope.base = l.Real("rope.freq_base");
  m.rope.original_context = l.Int("rope.scaling.original_context_length");
  m.rope.longrope_amplitude = float(l.Real("rope.scaling.attn_factor"));
  m.rope.scaling_kind = "longrope";
  if (l.Field("rope.scaling.type") &&
      l.String("rope.scaling.type", "longrope") != "longrope")
    l.Fail("Phi3 requires LongRoPE factors");
  if (m.key_head_width != 128 || m.rope.width != 96 ||
      m.rope.original_context != 4096)
    l.Fail("unsupported Phi3 short-factor rotary geometry");
  BindGlobals(l, m);
  l.Bind(m, m.globals, "rope_factors_short", {48});
  l.Bind(m, m.globals, "rope_factors_long", {48});
  const auto window = l.Int("attention.sliding_window", 0, false);
  for (auto &d : m.layers) {
    d.attention_ordinal = d.index;
    d.attention_window = window;
    d.rope_base = m.rope.base;
    const auto q = Product(d.query_heads, m.key_head_width);
    const auto kv = Product(d.kv_heads, m.key_head_width);
    l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "post_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "qkv", {m.embedding_width, q + Product(2, kv)},
           d.index);
    l.Bind(m, d.tensors, "attention_output", {q, m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "gate_up",
           {m.embedding_width, Product(2, d.feed_forward_width)}, d.index);
    l.Bind(m, d.tensors, "ffn_down", {d.feed_forward_width, m.embedding_width},
           d.index);
  }
}
} // namespace
const ModelArchitecture kPhi3Architecture{"phi3", LoadPhi3, Phi3TensorSuffix};
} // namespace hrx::model::internal
