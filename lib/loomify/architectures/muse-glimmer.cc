// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/assembly_registry.h"
namespace hrx::loomify_gguf::internal {
bool EmitMuseGlimmer(const model::ModelDescriptor &m, const std::string &asset,
                     const ConfigurationSettings &s, ConfigurationFacts *out,
                     std::string *error) {
  constexpr uint64_t E = 6656, Q = 4096, KV = 256, H = 128, V = 202048,
                     F = 19968;
  if (!out || asset.empty() || m.family != "muse-glimmer" ||
      m.embedding_width != E || m.vocabulary_size != V ||
      m.layers.size() != 52 || m.key_head_width != H ||
      m.value_head_width != H || m.rope.width != H || m.rope.base != 500000 ||
      ((m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear") ||
       m.rope.scaling_factor != 1) ||
      m.rms_epsilon != double(float(1e-5)) || m.training_context != 131072 ||
      s.context_capacity > 131072 || m.output_tied_to_embedding || m.ssm ||
      m.short_convolution || m.routed_experts)
    return Fail(error, "unsupported Muse-Glimmer geometry or scalar profile");
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      (embedding.storage_tag != 8 && embedding.storage_tag != 14) ||
      !p.CanonicalProjection(m.globals, "output", E, V, std::nullopt,
                             &output) ||
      output.storage_tag != embedding.storage_tag ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return Fail(error, "unsupported Muse-Glimmer root tensors");
  const bool q8 = embedding.storage_tag == 8;
  p.Projection(*Role(m.globals, "output"), E, V);
  ConfigRows attention, ffn, gates, windows;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool local = i % 4 != 3;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.query_heads != 32 || l.kv_heads != 2 || l.feed_forward_width != F ||
        l.attention_window != (local ? 2048u : 0u) || l.rope_enabled != local ||
        l.rope_width != (local ? H : 0u) || l.rope_base != 500000 ||
        l.recurrent_ordinal || l.convolution_ordinal)
      return Fail(error, "unsupported Muse-Glimmer layer schedule");
    for (const char *r :
         {"input_norm", "attention_post_norm", "ffn_norm", "ffn_post_norm"})
      if (!p.Tensor(l.tensors, r, E, 1, {0}, i))
        return false;
    for (const char *r : {"query_norm", "key_norm"})
      if (!p.Tensor(l.tensors, r, H, 1, {0}, i))
        return false;
    for (const char *r : {"query", "key", "value", "attention_output",
                          "attention_gate", "ffn_gate", "ffn_up", "ffn_down"}) {
      const std::string_view role(r);
      const uint32_t expected =
          q8 ? (role.substr(0, 4) == "ffn_" ? 12 : 8)
             : ((role == "key" || role == "value")              ? 14
                : (role == "query" || role == "attention_gate") ? 12
                                                                : 13);
      const auto *t = Role(l.tensors, r);
      if (!t || t->storage_type != expected)
        return Fail(error, "unsupported Muse-Glimmer role encoding: " +
                               std::string(r));
    }
    CanonicalProjectionFacts gate;
    if (!BindOrdinaryAttentionMatrices(p, l, E, Q, KV, attention) ||
        !BindFfnProjections(p, l, E, {12, 13}, ffn) ||
        !p.CanonicalProjection(l.tensors, "attention_gate", E, Q, i, &gate))
      return false;
    p.Projection(*Role(l.tensors, "attention_gate"), E, Q);
    gates.push_back({gate.storage_tag, gate.weight_bytes});
    windows.push_back({l.attention_window, l.rope_enabled ? 1u : 0u});
  }
  if (!EmitOrdinaryDecoderFacts(p, m, s, "muse-glimmer", Q, KV, embedding,
                                attention, ffn))
    return false;
  p.Index("muse-glimmer.model.output_tag", output.storage_tag);
  p.Index("muse-glimmer.model.tie_word_embeddings", 0);
  p.Real("muse-glimmer.model.post_epsilon", float(1e-8));
  p.Real("muse-glimmer.model.logit_scale", float(0.1961161345243454));
  p.Real("muse-glimmer.model.logit_cap", 20);
  p.Lookup("loomify.config.layer_gate", gates);
  p.Lookup("loomify.config.layer_window", windows);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
