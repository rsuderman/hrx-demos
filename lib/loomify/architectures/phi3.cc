// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitPhi3(const model::ModelDescriptor &m, const std::string &asset,
              const ConfigurationSettings &s, ConfigurationFacts *out,
              std::string *error) {
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  if (!out || asset.empty() || m.family != "phi3" || m.layers.empty() ||
      m.layers.size() > 64 || !E || E > 32768 || E % 256 || !V || V > 262144 ||
      H != 128 || m.value_head_width != H || m.rope.width != 96 ||
      m.rope.original_context != 4096 || m.rope.scaling_kind != "longrope" ||
      !PositiveF32(m.rope.base) || m.rope.base <= 1 ||
      !PositiveF32(m.rope.longrope_amplitude) || !PositiveF32(m.rms_epsilon) ||
      m.ssm || m.short_convolution || m.routed_experts ||
      !m.output_tied_to_embedding || s.context_capacity > 4096)
    return Fail(error, "unsupported Phi3 short-factor geometry or context");
  const auto QH = m.layers.front().query_heads, KH = m.layers.front().kv_heads;
  uint64_t Q, KV;
  if (!QH || QH > 128 || !KH || KH > QH || QH % KH || !Product(QH, H, &Q) ||
      Q > 32768 || !Product(KH, H, &KV) || Q % 256 || KV % 256 ||
      Q + 2 * KV > 32768)
    return Fail(error, "unsupported Phi3 attention head geometry");
  Producer p;
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.Tensor(m.globals, "output", E, V, {14}) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}) ||
      !p.Tensor(m.globals, "rope_factors_short", 48, 1, {0}))
    return false;
  const auto *long_factors = Role(m.globals, "rope_factors_long");
  if (!long_factors || long_factors->rank != 1 ||
      long_factors->normalized_extents != std::array<int64_t, 4>{48, 1, 1, 1} ||
      long_factors->storage_type != 0 || long_factors->byte_size != 192)
    return Fail(error, "unsupported Phi3 long-factor source extent");
  if (Role(m.globals, "output")->name !=
      Role(m.globals, "token_embedding")->name)
    return Fail(error, "Phi3 tied output must alias the original embedding");
  p.Projection(*Role(m.globals, "output"), E, V);
  ConfigRows attention, ffn;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto F = l.feed_forward_width;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != QH || l.kv_heads != KH || !F || F > 16384 || F % 256 ||
        l.rope_base != m.rope.base ||
        (l.attention_window && l.attention_window < s.context_capacity))
      return Fail(error, "unsupported Phi3 layer geometry or attention window");
    if (!p.Tensor(l.tensors, "input_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "post_norm", E, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "qkv", E, Q + 2 * KV, {13}, l.index) ||
        !p.Tensor(l.tensors, "attention_output", Q, E, {12, 14}, l.index) ||
        !p.Tensor(l.tensors, "gate_up", E, 2 * F, {12}, l.index) ||
        !p.Tensor(l.tensors, "ffn_down", F, E, {12, 14}, l.index))
      return false;
    const auto &qkv = *Role(l.tensors, "qkv"),
               &o = *Role(l.tensors, "attention_output"),
               &gu = *Role(l.tensors, "gate_up"),
               &d = *Role(l.tensors, "ffn_down");
    for (const auto &projection : std::vector<
             std::tuple<const model::TensorRecord *, uint64_t, uint64_t>>{
             {&qkv, E, Q + 2 * KV}, {&o, Q, E}, {&gu, E, 2 * F}, {&d, F, E}}) {
      CanonicalProjectionFacts checked;
      if (!CheckCanonicalProjection(*std::get<0>(projection),
                                    std::get<1>(projection),
                                    std::get<2>(projection), &checked, error))
        return false;
      p.Projection(*std::get<0>(projection), std::get<1>(projection),
                   std::get<2>(projection));
    }
    attention.push_back(
        {qkv.storage_type, o.storage_type, qkv.byte_size, o.byte_size});
    ffn.push_back(
        {F, gu.storage_type, d.storage_type, gu.byte_size, d.byte_size});
  }
  EmitOrdinaryDecoderFacts(p, m, s, "phi3", Q, KV, embedding, attention, ffn);
  p.Real("phi3.model.rope_amplitude", m.rope.longrope_amplitude);
  p.Index("phi3.model.output_tag", Role(m.globals, "output")->storage_type);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
