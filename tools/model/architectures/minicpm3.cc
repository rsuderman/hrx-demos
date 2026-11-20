// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/assembly_registry.h"
namespace hrx::model::internal {
namespace {
const char *MiniCpm3TensorSuffix(std::string_view role, bool layer) {
  if (!layer) {
    if (role == "rope_factors_short")
      return "rope_factors_short.weight";
    if (role == "rope_factors_long")
      return "rope_factors_long.weight";
    return nullptr;
  }
  if (role == "post_norm")
    return "ffn_norm.weight";
  if (role == "query_a")
    return "attn_q_a.weight";
  if (role == "query_a_norm")
    return "attn_q_a_norm.weight";
  if (role == "query_b")
    return "attn_q_b.weight";
  if (role == "kv_a")
    return "attn_kv_a_mqa.weight";
  if (role == "kv_a_norm")
    return "attn_kv_a_norm.weight";
  if (role == "kv_b")
    return "attn_kv_b.weight";
  return nullptr;
}
void LoadMiniCpm3(const Loader &l, ModelDescriptor &m) {
  RejectHeadNorms(l, "MiniCPM3");
  for (const char *key : {"expert_count", "expert_used_count"})
    if (l.Int(key, 0, false))
      l.Fail("unsupported MiniCPM3 routed experts");
  ReadDecoderGeometry(l, m, false, false, "feed_forward_length", true);
  m.low_rank_attention = LowRankAttentionDescriptor{
      l.Int("attention.q_lora_rank"), l.Int("attention.kv_lora_rank")};
  ReadRope(l, m, l.Real("rope.freq_base", 10000));
  m.rope.longrope_amplitude = float(l.Real("rope.scaling.attn_factor", 1));
  if (m.key_head_width != 96 || m.value_head_width != 64 || m.rope.width != 32)
    l.Fail("unsupported MiniCPM3 positional/nonpositional head geometry");
  BindGlobals(l, m);
  l.Bind(m, m.globals, "rope_factors_short", {16});
  l.Bind(m, m.globals, "rope_factors_long", {16});
  const auto qa = m.low_rank_attention->query_rank,
             kv = m.low_rank_attention->kv_rank;
  for (auto &d : m.layers) {
    d.attention_ordinal = d.index;
    d.rope_base = m.rope.base;
    d.rope_width = m.rope.width;
    d.attention_window = l.Int("attention.sliding_window", 0, false);
    l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "query_a", {m.embedding_width, qa}, d.index);
    l.Bind(m, d.tensors, "query_a_norm", {qa}, d.index);
    l.Bind(m, d.tensors, "query_b", {qa, Product(d.query_heads, 96)}, d.index);
    l.Bind(m, d.tensors, "kv_a", {m.embedding_width, kv + 32}, d.index);
    l.Bind(m, d.tensors, "kv_a_norm", {kv}, d.index);
    l.Bind(m, d.tensors, "kv_b", {kv, Product(d.kv_heads, 128)}, d.index);
    l.Bind(m, d.tensors, "attention_output",
           {Product(d.query_heads, 64), m.embedding_width}, d.index);
    l.Bind(m, d.tensors, "post_norm", {m.embedding_width}, d.index);
    BindFeedForward(l, m, d);
  }
}
} // namespace
const ModelArchitecture kMiniCpm3Architecture{"minicpm3", LoadMiniCpm3,
                                              MiniCpm3TensorSuffix};
} // namespace hrx::model::internal
