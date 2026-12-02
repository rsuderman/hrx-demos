// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/padded_attention.h"
#include "tools/model/architecture_spec.h"
#include "tools/model/architectures/qwen35moe_capabilities.h"
namespace hrx::loomify_gguf::internal {
bool ReadGemma4SourceFacts(FILE *file, uint64_t size, model::ModelDescriptor *m,
                           std::string *error) {
  if (!m || m->family != "gemma4")
    return Fail(error, "invalid Gemma4 source facts");
  const auto *frequency = Role(m->globals, "rope_frequencies");
  uint64_t pairs = 0;
  if (!frequency)
    return Fail(error, "missing Gemma4 frequency source role");
  if (!ReadProportionalRotaryPairs(file, size, *frequency, m->key_head_width,
                                   &pairs, error))
    return false;
  m->rope.proportional_pairs = pairs;
  if (error)
    error->clear();
  return true;
}
bool EmitPaddedDecoderFacts(Producer &p, const model::ModelDescriptor &m,
                            const ConfigurationSettings &s,
                            const model::ArchitectureSpec &spec,
                            const OrdinaryLayout &layout,
                            const OrdinaryEmbeddingFacts &embedding,
                            const CanonicalProjectionFacts &output) {
  auto *error = p.error;
  const auto E = m.embedding_width, V = m.vocabulary_size;
  const bool routed = m.routed_experts.has_value();
  const auto P = m.layer_input_width;
  const bool dense12 = !routed && !P && !m.shared_kv_layers && E == 3840 &&
                       m.layers.size() == 48;
  const bool dense31 = !routed && !P && !m.shared_kv_layers && E == 5376 &&
                       m.layers.size() == 60;
  const bool efficient_small = !routed && E == 1536 && m.layers.size() == 35 &&
                               P == 256 && m.shared_kv_layers == 20;
  const bool layer_input = !routed && E == 2560 && m.layers.size() == 42 &&
                           P == 256 && m.shared_kv_layers == 18;
  if (V != 262144 || m.key_head_width != 512 || m.value_head_width != 512 ||
      m.rope.width != 512 || !m.rope.proportional_pairs ||
      m.rope.proportional_pairs > 256 || m.final_logit_softcap != 30 ||
      !m.output_tied_to_embedding || m.ssm || m.short_convolution ||
      m.vision_language || !PositiveF32(m.rms_epsilon) ||
      !PositiveF32(m.rope.base) || m.rope.base < 1 ||
      m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear"))
    return Fail(error, "unsupported Gemma4 profile or missing source facts");
  if (!p.Tensor(m.globals, "rope_frequencies", 256, 1, {0}))
    return false;
  if (routed) {
    const auto &e = *m.routed_experts;
    if (E != 2816 || m.layers.size() != 30 || P || m.shared_kv_layers ||
        e.expert_count != 128 || e.experts_per_token != 8 ||
        e.feed_forward_width != 704 || e.shared_feed_forward_width ||
        e.leading_dense_layers)
      return Fail(error, "unsupported Gemma4 routed profile");
  } else if (!(dense12 || dense31 || layer_input || efficient_small)) {
    return Fail(error, "unsupported Gemma4 dense profile");
  }
  const uint64_t query_heads = routed || dense12 ? 16 : (dense31 ? 32 : 8),
                 local_heads = routed || dense12
                                   ? 8
                                   : (dense31 ? 16 : (efficient_small ? 1 : 2)),
                 global_heads =
                     dense12 ? 1 : (dense31 ? 4 : (efficient_small ? 1 : 2)),
                 feed_forward =
                     routed ? 2112
                            : (dense12 ? 15360 : (dense31 ? 21504 : 10240));
  const auto pool = layout.pool_capacity, base = layout.cache_base;
  std::vector<PaddedAttentionLayer> layers;
  double local_base = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool local = l.attention_window != 0;
    const uint64_t period = efficient_small ? 5 : 6;
    const uint64_t expected_ffn =
        efficient_small ? (i < 15 ? 6144 : 12288) : feed_forward;
    const uint64_t H = local ? 256 : 512,
                   KH = local ? local_heads : global_heads;
    if ((l.attention_window != 0) != (i % period != period - 1) ||
        l.index != i || l.kind != model::LayerKind::kAttention ||
        l.attention_ordinal != i || l.recurrent_ordinal ||
        l.convolution_ordinal || l.query_heads != query_heads ||
        l.kv_heads != KH || l.key_head_width != H || l.value_head_width != H ||
        l.rope_width != H || l.feed_forward_width != expected_ffn ||
        (local && l.attention_window != (P ? 512u : 1024u)) ||
        (!PositiveF32(l.rope_base) || l.rope_base < 1) ||
        (!local && l.rope_base != m.rope.base))
      return Fail(error, "invalid Gemma4 mixed-width layer facts");
    if (local) {
      if (local_base && local_base != l.rope_base)
        return Fail(error, "inconsistent Gemma4 local rotary base");
      local_base = l.rope_base;
    }
    layers.push_back({H, l.query_heads, KH});
  }
  if (!local_base)
    return Fail(error, "Gemma4 base requires local layers");
  PaddedAttentionCache cache;
  if (!DerivePaddedAttentionCache(layers, pool, base, UINT64_MAX, true, &cache,
                                  error))
    return false;
  const auto M = cache.row_stride / 2;
  std::vector<std::vector<uint64_t>> geometry, attention, ffn, experts, ple,
      cache_roles;
  const auto producers = m.layers.size() - m.shared_kv_layers;
  std::vector<size_t> owners;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    size_t owner = i;
    if (i >= producers) {
      owner = producers;
      for (size_t j = 0; j < producers; ++j)
        if (m.layers[j].attention_window == m.layers[i].attention_window &&
            m.layers[j].key_head_width == m.layers[i].key_head_width &&
            m.layers[j].kv_heads == m.layers[i].kv_heads)
          owner = j;
      if (owner == producers)
        return Fail(error, "Gemma4 shared cache has no compatible producer");
    }
    owners.push_back(owner);
  }
  CanonicalProjectionFacts ple_projection;
  OrdinaryEmbeddingFacts ple_embedding;
  if (P && (!p.CanonicalProjection(m.globals, "layer_input_projection", E,
                                   P * m.layers.size(), {}, &ple_projection) ||
            !p.OrdinaryEmbedding(m.globals, "layer_input_embedding",
                                 P * m.layers.size(), V, &ple_embedding) ||
            !p.Tensor(m.globals, "layer_input_norm", P, 1, {0})))
    return false;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto H = l.key_head_width, Q = H * l.query_heads, KV = H * l.kv_heads,
               F = l.feed_forward_width;
    const bool local = l.attention_window != 0;
    for (const char *role :
         {"input_norm", "attention_post_norm", "ffn_norm", "ffn_post_norm"})
      if (!p.Tensor(l.tensors, role, E, 1, {0}, l.index))
        return false;
    if (!p.Tensor(l.tensors, "layer_output_scale", 1, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "query_norm", H, 1, {0}, l.index) ||
        !p.Tensor(l.tensors, "key_norm", H, 1, {0}, l.index))
      return false;
    CanonicalProjectionFacts q{}, k{}, v{}, o{}, g{}, u{}, d{};
    if (!p.CanonicalProjection(l.tensors, "query", E, Q, l.index, &q) ||
        !p.CanonicalProjection(l.tensors, "attention_output", Q, E, l.index,
                               &o))
      return false;
    const bool publish = owners[i] == i;
    const bool explicit_value = local || P;
    if (publish && !p.CanonicalProjection(l.tensors, "key", E, KV, l.index, &k))
      return false;
    if (publish && explicit_value) {
      if (!p.CanonicalProjection(l.tensors, "value", E, KV, l.index, &v))
        return false;
    } else if (!explicit_value && Role(l.tensors, "value"))
      return Fail(error, "Gemma4 routed global V must consume raw K");
    if (!p.CanonicalProjection(l.tensors, "ffn_gate", E, F, l.index, &g) ||
        !p.CanonicalProjection(l.tensors, "ffn_up", E, F, l.index, &u))
      return false;
    if (routed) {
      for (const char *role : {"expert_input_norm", "dense_branch_norm",
                               "expert_branch_norm", "expert_router_scale"})
        if (!p.Tensor(l.tensors, role, E, 1, {0}, l.index))
          return false;
      if (!p.Tensor(l.tensors, "ffn_down", F, E, {6, 8}, l.index, 2) ||
          !p.Tensor(l.tensors, "expert_router", E, 128, {0}, l.index, 2) ||
          !p.Tensor(l.tensors, "expert_down_scale", 128, 1, {0}, l.index) ||
          !p.TensorShape(l.tensors, "expert_gate_up", {E, 1408, 128}, {12},
                         l.index) ||
          !p.TensorShape(l.tensors, "expert_down", {704, E, 128}, {6, 8},
                         l.index))
        return false;
      const auto *down = Role(l.tensors, "ffn_down"),
                 *gu = Role(l.tensors, "expert_gate_up"),
                 *ed = Role(l.tensors, "expert_down");
      d = {down->storage_type, down->byte_size, F, E};
      AppendFusedExpertRow(experts,
                           {E, 704, 128, gu->storage_type, ed->storage_type,
                            gu->byte_size, ed->byte_size});
      ple.push_back({0, 0, 0, 0});
    } else {
      if (!p.CanonicalProjection(l.tensors, "ffn_down", F, E, l.index, &d))
        return false;
      if (P) {
        CanonicalProjectionFacts pg, po;
        if (!p.CanonicalProjection(l.tensors, "layer_input_gate", E, P, l.index,
                                   &pg) ||
            !p.CanonicalProjection(l.tensors, "layer_input_output", P, E,
                                   l.index, &po) ||
            !p.Tensor(l.tensors, "layer_input_post_norm", E, 1, {0}, l.index))
          return false;
        ple.push_back(
            {pg.storage_tag, po.storage_tag, pg.weight_bytes, po.weight_bytes});
      } else {
        ple.push_back({0, 0, 0, 0});
      }
      experts.push_back({0, 0, 0, 0});
    }
    cache_roles.push_back(
        {owners[i], publish ? 1u : 0u, explicit_value ? 1u : 0u});
    geometry.push_back({H, l.query_heads, l.kv_heads, Q, KV, l.attention_window,
                        local ? H / 2 : m.rope.proportional_pairs,
                        cache.planes[owners[i]][0],
                        cache.planes[owners[i]][1]});
    attention.push_back({q.storage_tag, k.storage_tag,
                         explicit_value ? v.storage_tag : 0, o.storage_tag,
                         q.weight_bytes, k.weight_bytes,
                         explicit_value ? v.weight_bytes : 0, o.weight_bytes});
    const FfnValues ffn_values{E,
                               F,
                               g.storage_tag,
                               u.storage_tag,
                               d.storage_tag,
                               g.weight_bytes,
                               u.weight_bytes,
                               d.weight_bytes};
    // The routed down matrix is admitted separately and never contributes to
    // dense projection capacities. Its existing row still shares the
    // serializer.
    if (routed)
      AppendFfnRow(ffn, ffn_values);
    else if (!BuildFfnConfig(p, ffn_values, ffn))
      return false;
  }
  EmitDecoderRootFacts(p, m, spec, embedding);
  EmitDecoderStateFacts(p, m, s, layout, m.layers.size(), M, base);
  p.Real("loomify.model.embedding_scale", float(std::sqrt(double(E))));
  for (const auto &fact : std::vector<std::pair<const char *, uint64_t>>{
           {"padded_kv_width", M},
           {"cache_bytes", cache.arena_end},
           {"map_count", (s.context_capacity + 63) / 64}})
    p.Index(std::string("gemma4.model.") + fact.first, fact.second);
  p.Index("gemma4.model.ffn_kind", routed ? 1 : 0);
  p.Index("gemma4.model.layer_input_width", P);
  p.Index("gemma4.model.layer_input_projection_tag",
          P ? ple_projection.storage_tag : 0);
  p.Index("gemma4.model.layer_input_projection_bytes",
          P ? ple_projection.weight_bytes : 0);
  p.Index("gemma4.model.layer_input_embedding_tag",
          P ? ple_embedding.storage_tag : 0);
  p.Index("gemma4.model.layer_input_embedding_bytes",
          P ? ple_embedding.weight_bytes : 0);
  p.Real("gemma4.model.layer_input_model_scale",
         float(1 / std::sqrt(double(E))));
  p.Real("gemma4.model.layer_input_embedding_scale",
         float(std::sqrt(double(P))));
  p.Real("gemma4.model.layer_input_combine_scale", float(1 / std::sqrt(2.0)));
  p.Real("gemma4.model.local_rope_step",
         float(-2 * std::log(local_base) / 256));
  p.Real("gemma4.model.global_rope_step",
         float(-2 * std::log(m.rope.base) / 512));
  p.Real("gemma4.model.final_logit_softcap", float(m.final_logit_softcap));
  p.Lookup("loomify.config.layer_geometry", geometry);
  p.Lookup("loomify.config.layer_attention", attention);
  p.Lookup("loomify.config.layer_ffn", ffn);
  p.Lookup("loomify.config.layer_experts", experts);
  p.Lookup("loomify.config.layer_ple", ple);
  p.Lookup("loomify.config.layer_cache_role", cache_roles);
  if (!s.runtime_pool_keys.empty())
    p.text << "config.decl @loomify.attention.pool_capacity : index\n";
  // Plane identities are fixed; their byte origins depend on the cold pool.
  // The serving-only assumptions follow from preparation's bounds and the
  // checked maximum geometry above. Direct numerical declarations stay intact.
  const bool late_pool = !s.runtime_pool_keys.empty();
  p.text
      << "func.def public pure inline @loomify.config.layer_cache_geometry(%layer: index) -> (index, index, index, index) {\n"
         "  %owner, %publish, %value = func.call pure @loomify.config.layer_cache_role(%layer) : (index) -> (index, index, index)\n"
         "  %pool = config.get @loomify.attention.pool_capacity : index\n";
  if (late_pool)
    p.text << "  %bounded_pool = index.assume %pool [range(%pool, " << pool
           << ", 4194304), multiple_of(%pool, 64)] : index\n";
  p.text << "  %width = index.constant " << M << " : index\n"
         << "  %base = index.constant " << base << " : index\n"
         << "  %planes = index.constant " << 2 * m.layers.size()
         << " : index\n"
            "  %one = index.constant 1 : index\n"
            "  %two = index.constant 2 : index\n"
         << "  %elements = index.mul %" << (late_pool ? "bounded_pool" : "pool")
         << ", %width : index\n"
            "  %stride = index.mul %elements, %two : index\n"
            "  %kp = index.mul %owner, %two : index\n"
            "  %ko0 = index.mul %kp, %stride : index\n"
            "  %ko = index.add %base, %ko0 : index\n";
  if (late_pool)
    p.text
        << "  %bounded_ko = index.assume %ko [range(%ko, 0, 9223372036854775807), multiple_of(%ko, 4)] : index\n";
  p.text << "  %vo = index.add %" << (late_pool ? "bounded_ko" : "ko")
         << ", %stride : index\n";
  if (late_pool)
    p.text
        << "  %bounded_vo = index.assume %vo [range(%vo, 0, 9223372036854775807), multiple_of(%vo, 4)] : index\n";
  p.text << "  %bytes0 = index.mul %planes, %stride : index\n"
            "  %bytes = index.add %base, %bytes0 : index\n";
  // owner < layer_count, so the owner's V-plane end is a safe prefix of
  // the full admitted arena. Using that exact view extent also preserves the
  // native padded operation's containment predicate without correlated bounds.
  if (late_pool)
    p.text
        << "  %end = index.add %bounded_vo, %stride : index\n"
           "  %bounded_bytes = index.assume %end [range(%end, 1, 9223372036854775807)] : index\n"
           "  func.return %bounded_bytes, %bounded_ko, %bounded_vo, %bounded_pool : index, index, index, index\n}\n";
  else
    p.text
        << "  func.return %bytes, %ko, %vo, %pool : index, index, index, index\n}\n";
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (const auto &x : p.identities)
    ranges.push_back({x.second.absolute_offset,
                      x.second.absolute_offset + x.second.byte_size});
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second)
      return Fail(error, "overlapping Gemma4 tensor ranges");
  return true;
}
bool EmitGatedDeltaFacts(Producer &p, const model::ModelDescriptor &m,
                         const ConfigurationSettings &o,
                         const model::ArchitectureSpec &spec,
                         const OrdinaryLayout &layout,
                         const OrdinaryEmbeddingFacts &embedding) {
  auto *error = p.error;
  std::optional<uint32_t> layer;
  auto tensor = [&](const auto &bindings, const std::string &role, uint64_t in,
                    uint64_t out, std::initializer_list<uint32_t> tags) {
    return p.Tensor(bindings, role, in, out, tags, layer);
  };
  const bool routed = spec.ffn == model::FeedForward::kRouted;
  if (!m.ssm || m.layers.empty() || m.layers.size() > 64 ||
      (m.stored_layer_count && m.stored_layer_count < m.layers.size()))
    return Fail(
        error,
        "Qwen configuration requires supported layer identities and SSM facts");
  const uint64_t E = m.embedding_width, V = m.vocabulary_size;
  const uint64_t F = m.layers.front().feed_forward_width;
  const uint64_t QH = m.layers.front().query_heads,
                 KH = m.layers.front().kv_heads;
  const uint64_t G = m.ssm->value_heads, K = m.ssm->key_heads;
  const uint64_t D = m.ssm->state_width, H = m.key_head_width;
  const uint64_t W = m.ssm->inner_width;
  if (!E || !V || !F || !QH || !KH || QH % KH || !H ||
      H != m.value_head_width || !K || !G || G % K || !D || !W || W % D ||
      W / D != G || !m.ssm->convolution_kernel || !PositiveF32(m.rms_epsilon) ||
      !m.rope.width || m.rope.width % 2 || m.rope.width > H ||
      !PositiveF32(m.rope.base) || m.rope.base < 1 ||
      m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear"))
    return Fail(error,
                "inconsistent Qwen numerical or unsupported rotary facts");
  uint64_t sections = 0;
  for (auto section : m.rope.sections)
    if (!Sum(sections, section, &sections))
      return Fail(error, "overflowing Qwen rotary sections");
  uint64_t section_width;
  if (!Product(2, sections, &section_width) || section_width != m.rope.width)
    return Fail(error, "inconsistent Qwen rotary sections");
  uint64_t attention_width, query_gate_width, kv_width;
  if (!Product(QH, H, &attention_width) ||
      !Product(2, attention_width, &query_gate_width) ||
      !Product(KH, H, &kv_width))
    return Fail(error, "overflowing Qwen attention geometry");
  uint64_t key_channels, QKV, expected_history, expected_state;
  if (!Product(K, D, &key_channels) || !Product(2, key_channels, &QKV) ||
      !Sum(QKV, W, &QKV) ||
      !Product(m.ssm->convolution_kernel - 1, QKV, &expected_history) ||
      !Product(D, W, &expected_state) ||
      expected_history != m.ssm->convolution_history_elements ||
      expected_state != m.ssm->recurrent_state_elements)
    return Fail(error, "inconsistent or overflowing Qwen recurrent geometry");
  if (routed && !model::CheckQwen35MoeCapabilities(m, error))
    return false;
  if (!routed && m.routed_experts)
    return Fail(error, "dense Qwen35 cannot consume routed experts");
  uint64_t gdn_count = 0, attention_count = 0;
  std::vector<std::vector<uint64_t>> routes, ffn, attention_projections,
      gdn_projections, experts, shared;
  for (size_t slot = 0; slot < m.layers.size(); ++slot) {
    const auto &l = m.layers[slot];
    layer = l.index;
    if (l.index != slot || l.feed_forward_width != F || l.query_heads != QH ||
        l.kv_heads != KH)
      return Fail(error, "unsupported Qwen layer identity or geometry");
    const auto &t = l.tensors;
    if (!tensor(t, "input_norm", E, 1, {0}) ||
        !tensor(t, "post_norm", E, 1, {0}))
      return false;
    if (routed) {
      if (!p.Tensor(t, "expert_router", E, 256, {0}, l.index, 2) ||
          !BindExpertMatrices(p, l, E, F, 256, experts, {12, 14}, {12, 14, 8},
                              {12, 13, 14, 8}) ||
          !p.Tensor(t, "shared_router", E, 1, {0}, l.index,
                    Role(t, "shared_router") ? Role(t, "shared_router")->rank
                                             : 1))
        return false;
      FfnValues values;
      if (!BindSharedFfn(p, l, E, F, &values, {12, 14, 8}))
        return false;
      AppendFfnFormatsRow(shared, values);
    } else if (!BindFfnProjections(p, l, E, {}, ffn))
      return false;
    if (l.kind == model::LayerKind::kGatedDeltaNet) {
      if (!l.recurrent_ordinal || *l.recurrent_ordinal != gdn_count ||
          l.attention_ordinal)
        return Fail(error,
                    "Qwen recurrent ordinal disagrees with descriptor order");
      routes.push_back({1, l.index, gdn_count++});
      if (!tensor(t, "recurrent_qkv", E, QKV, {}) ||
          !tensor(t, "recurrent_gate", E, W, {}) ||
          !tensor(t, "convolution", m.ssm->convolution_kernel, QKV, {0}) ||
          !tensor(t, "dt_bias", G, 1, {0}) || !tensor(t, "decay", G, 1, {0}) ||
          !tensor(t, "alpha", E, G, {}) || !tensor(t, "beta", E, G, {}) ||
          !tensor(t, "recurrent_norm", D, 1, {0}) ||
          !tensor(t, "recurrent_output", W, E, {}))
        return false;
      const auto &qkv = *Role(t, "recurrent_qkv"),
                 &gate = *Role(t, "recurrent_gate"), &alpha = *Role(t, "alpha"),
                 &beta = *Role(t, "beta"),
                 &output = *Role(t, "recurrent_output");
      if (!BuildGdnProjectionConfig(
              p,
              {E, QKV, W, G, qkv.storage_type, gate.storage_type,
               alpha.storage_type, beta.storage_type, output.storage_type,
               qkv.byte_size, gate.byte_size, alpha.byte_size, beta.byte_size,
               output.byte_size},
              gdn_projections))
        return false;
    } else if (l.kind == model::LayerKind::kAttention) {
      if (!l.attention_ordinal || *l.attention_ordinal != attention_count ||
          l.recurrent_ordinal)
        return Fail(error,
                    "Qwen attention ordinal disagrees with descriptor order");
      routes.push_back({0, l.index, attention_count++});
      if (!tensor(t, "query", E, query_gate_width, {}) ||
          !tensor(t, "key", E, kv_width, {}) ||
          !tensor(t, "value", E, kv_width, {}) ||
          !tensor(t, "attention_output", attention_width, E, {}) ||
          !tensor(t, "query_norm", H, 1, {0}) ||
          !tensor(t, "key_norm", H, 1, {0}))
        return false;
      const auto &q = *Role(t, "query"), &k = *Role(t, "key"),
                 &v = *Role(t, "value"), &output = *Role(t, "attention_output");
      if (!BuildAttentionConfig(p,
                                {E, query_gate_width, kv_width, kv_width,
                                 attention_width, q.storage_type,
                                 k.storage_type, v.storage_type,
                                 output.storage_type, q.byte_size, k.byte_size,
                                 v.byte_size, output.byte_size},
                                attention_projections))
        return false;
    } else
      return Fail(error, "unsupported Qwen layer kind");
  }
  // These are the complete consumers' actual ordinal bounds, not a checkpoint
  // layer ratio. Both lookup products currently require at least one row.
  if (!gdn_count || gdn_count > 48 || !attention_count || attention_count > 16)
    return Fail(error, "unsupported Qwen recurrent/attention ordinal counts");
  const auto pool = layout.pool_capacity;
  RecurrentSizes recurrent;
  uint64_t layer_bytes, state_bytes;
  uint64_t plane_token_bytes, all_token_bytes, capacity_bytes, private_stride,
      arena_bytes;
  const auto plane_count = 2 * attention_count;
  if (!ComputeRecurrentSizes(m.ssm->convolution_kernel, QKV, D, W, &recurrent,
                             nullptr) ||
      !Sum(recurrent.convolution_history_bytes, recurrent.recurrent_state_bytes,
           &layer_bytes) ||
      !Product(gdn_count, layer_bytes, &state_bytes) ||
      !Product(KH, H, &plane_token_bytes) ||
      !Product(2, plane_token_bytes, &plane_token_bytes) ||
      !Product(plane_count, plane_token_bytes, &all_token_bytes) ||
      !Product(all_token_bytes, 4194304, &capacity_bytes) ||
      !Sum(state_bytes, 256 + 2048 + 256, &private_stride) ||
      !Sum(private_stride, capacity_bytes, &arena_bytes))
    return Fail(error, "overflowing Qwen state or cache allocation");
  const auto history_bytes = recurrent.convolution_history_bytes,
             recurrent_bytes = recurrent.recurrent_state_bytes;
  for (auto width : {E, F, W, QKV, query_gate_width, kv_width, V})
    if (!Product(width, 512 * 4, &capacity_bytes))
      return Fail(error, "overflowing Qwen scratch allocation");
  EmitDecoderModelFacts(p, m, spec, attention_width, kv_width, embedding);
  EmitDecoderStateFacts(p, m, o, layout, attention_count, kv_width,
                        private_stride, 256, state_bytes);
  p.Index("qwen.model.ffn_size", F);
  p.Index("qwen.model.checkpoint_layers",
          m.stored_layer_count ? m.stored_layer_count : m.layers.size());
  p.Index("loomify.model.attention_layer_count", attention_count);
  p.Index("qwen.model.query_gate_size", query_gate_width);
  p.Index("qwen.model.rope_size", m.rope.width);
  p.Index("qwen.model.rope_half", m.rope.width / 2);
  p.Real("qwen.model.rope_theta", m.rope.base);
  p.Real("qwen.model.head_divisor", H);
  p.Real("qwen.model.hidden_divisor", E);
  p.Real("qwen.model.gdn_divisor", D);
  p.Real("qwen.model.gdn_scale", 1.0 / std::sqrt(double(D)));
  p.Index("qwen.model.gdn_head_size", D);
  p.Index("qwen.model.gdn_key_heads", K);
  p.Index("qwen.model.gdn_value_heads", G);
  p.Index("qwen.model.gdn_width", W);
  p.Index("qwen.model.gdn_q_channels", K * D);
  p.Index("qwen.model.gdn_qkv_size", QKV);
  p.Index("qwen.model.gdn_v_base", 2 * K * D);
  p.Index("qwen.model.gdn_convolution_taps", m.ssm->convolution_kernel);
  p.Index("qwen.model.gdn_history_values", m.ssm->convolution_kernel - 1);
  p.Index("qwen.model.gdn_history_elements",
          m.ssm->convolution_history_elements);
  p.Index("qwen.model.gdn_history_bytes", history_bytes);
  p.Index("qwen.model.gdn_state_elements", m.ssm->recurrent_state_elements);
  p.Index("qwen.model.gdn_recurrent_bytes", recurrent_bytes);
  p.Index("qwen.model.gdn_layer_bytes", layer_bytes);
  p.Index("qwen.model.gdn_layers", gdn_count);
  p.Index("qwen.model.gdn_conv_elements", QKV * m.ssm->convolution_kernel);
  p.Index("qwen.model.gdn_value_channels_per_key_head", W / K);
  p.Index("qwen.model.gdn_column_tiles", D / 4);
  p.Index("qwen.model.gdn_qk_norm_elements", 2 * K);
  p.Index("qwen.model.gdn_inverse_row_bytes", 2 * K * 4);
  p.Index("qwen.model.gdn_gate_row_bytes", G * 4);
  p.Index("qwen.model.gdn_qkv_row_bytes", QKV * 4);
  // This inherited name is a byte row stride in the selected numerical body.
  p.Index("qwen.model.gdn_capture_qkv_elements", QKV * 4);
  p.Index("qwen.model.projection_row_bytes", W * 4);
  p.Index("qwen.model.hidden_row_bytes", E * 4);
  p.Index("qwen.model.ffn_row_bytes", F * 4);
  p.Index("qwen.model.query_gate_row_bytes", query_gate_width * 4);
  p.Index("qwen.model.kv_plane_token_bytes", plane_token_bytes);
  p.Index("qwen.model.kv_row_bytes", plane_token_bytes * 2);
  p.Index("qwen.model.target_kv_planes", plane_count);
  p.Index("qwen.model.target_kv_token_bytes", all_token_bytes);
  p.Index("qwen.model.head_gate_size", 2 * H);
  p.Index("qwen.model.hidden_qk_blocks", E / 256);
  p.Index("qwen.model.ffn_qk_blocks", F / 256);
  p.Index("qwen.model.hidden_q8_row_bytes", E / 128 * 144);
  p.Index("qwen.model.hidden_q8_depth4_bytes", 4 * E / 128 * 144);
  p.Index("qwen.model.projection_q8_row_bytes", W / 128 * 144);
  p.Index("qwen.model.projection_q8_depth4_bytes", 4 * W / 128 * 144);
  p.Index("qwen.model.ffn_q8_row_bytes", F / 128 * 144);
  p.Index("qwen.model.logits_row_bytes", V * 4);
  p.Index("qwen.model.argmax_partial_row_bytes", ((V + 4095) / 4096) * 4);
  p.Index("qwen.model.embedding_row_bytes",
          Role(m.globals, "token_embedding")->byte_size / V);
  p.Index("qwen.model.output_weight_row_bytes",
          Role(m.globals, "output")->byte_size / V);
  p.Index("qwen.model.projection_implementation", 1);
  p.Index("qwen.model.hidden_capacity_bytes", 512 * m.embedding_width * 4);
  p.Index("qwen.model.ffn_capacity_bytes", 512 * F * 4);
  p.Index("qwen.model.gdn_f16_capacity_bytes", 512 * W * 2);
  p.Index("qwen.model.gdn_gate_capacity_bytes", 512 * G * 4);
  p.Index("qwen.model.hidden_q8_capacity_bytes", 512 * E / 128 * 144);
  p.Index("qwen.model.kv_capacity_bytes", 512 * kv_width * 4);
  p.Index("qwen.model.projection_capacity_bytes",
          512 * std::max(W, attention_width) * 4);
  p.Index("qwen.model.qkv_capacity_bytes", 512 * QKV * 4);
  p.Index("qwen.model.query_gate_capacity_bytes", 512 * query_gate_width * 4);
  p.Index("qwen.model.embedding_chunks", E / 16);
  p.Index("qwen.model.output_projection_iterations", 1);
  p.Index("qwen.model.head_scratch_bytes", 1024);
  p.Index("qwen.model.attention_partial_split_bytes", 8 * (H + 2) * 4);
  p.Index("qwen.model.attention_partial_bytes", 10 * 8 * (H + 2) * 4);
  p.Index("qwen38.attention.decode_split_count", 10);
  // The ordinary one-token root shares the configured persistent layout.
  p.facts.specialized_decode = o.token_capacity > 1;
  p.Index("runner.qwen38.specialized_decode", p.facts.specialized_decode);
  p.Index("runner.qwen38.span_capacity", 1);
  p.Index("loomify.ffn.profile", 1);
  p.Lookup("loomify.config.layer_route", routes);
  p.Lookup("loomify.config.attention_projections", attention_projections);
  p.Lookup("loomify.config.gdn_projections", gdn_projections);
  if (routed) {
    p.Lookup("loomify.config.layer_experts", experts);
    p.Lookup("loomify.config.layer_shared_ffn", shared);
  } else {
    p.Lookup("loomify.config.layer_ffn", ffn);
  }
  return true;
}
} // namespace hrx::loomify_gguf::internal
