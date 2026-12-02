// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/rotary_frequencies.h"
#include "tools/model/architecture_spec.h"
#include <set>

namespace hrx::loomify_gguf::internal {
bool ValidateTextOnlyVisionFacts(const model::ModelDescriptor &m,
                                 bool interleaved, std::string *error) {
  if (!m.vision_language ||
      m.vision_language->interleaved_rope != interleaved ||
      m.vision_language->deepstack_layers > m.layers.size() ||
      (!interleaved && m.vision_language->deepstack_layers))
    return Fail(error, "unsupported text-only VL source profile");
  uint64_t total = 0;
  for (const auto section : m.vision_language->rope_sections) {
    if (section > 64)
      return Fail(error, "invalid text-only M-RoPE section extent");
    total += section;
  }
  if (total != 64 || m.key_head_width != 128 || m.value_head_width != 128 ||
      m.rope.width != 128)
    return Fail(error, "unsupported text-only M-RoPE head/section geometry");
  return true;
}
bool BindCanonicalAttentionMatrices(
    Producer &p, const model::LayerDescriptor &layer, uint64_t hidden,
    const AttentionSizes &sizes, ConfigRows &rows,
    std::initializer_list<uint32_t> formats, const char *encoding_error) {
  const char *roles[] = {"query", "key", "value", "attention_output"};
  const uint64_t inputs[] = {hidden, hidden, hidden, sizes.output_input_width};
  const uint64_t outputs[] = {sizes.query_width, sizes.key_width,
                              sizes.value_width, hidden};
  CanonicalProjectionFacts operands[4];
  for (size_t i = 0; i < 4; ++i) {
    if (formats.size()) {
      const auto *tensor = Role(layer.tensors, roles[i]);
      if (!tensor || std::find(formats.begin(), formats.end(),
                               tensor->storage_type) == formats.end())
        return Fail(p.error, encoding_error);
    }
    if (!p.CanonicalProjection(layer.tensors, roles[i], inputs[i], outputs[i],
                               layer.index, &operands[i]))
      return false;
  }
  AppendAttentionRow(rows,
                     {hidden, sizes.query_width, sizes.key_width,
                      sizes.value_width, sizes.output_input_width,
                      operands[0].storage_tag, operands[1].storage_tag,
                      operands[2].storage_tag, operands[3].storage_tag,
                      operands[0].weight_bytes, operands[1].weight_bytes,
                      operands[2].weight_bytes, operands[3].weight_bytes});
  return true;
}
bool BindOrdinaryAttentionMatrices(Producer &p, const model::LayerDescriptor &l,
                                   uint64_t E, uint64_t Q, uint64_t KV,
                                   ConfigRows &attention,
                                   std::initializer_list<uint32_t> formats) {
  if (!p.Tensor(l.tensors, "query", E, Q, formats, l.index) ||
      !p.Tensor(l.tensors, "key", E, KV, formats, l.index) ||
      !p.Tensor(l.tensors, "value", E, KV, formats, l.index) ||
      !p.Tensor(l.tensors, "attention_output", Q, E, formats, l.index))
    return false;
  const auto &q = *Role(l.tensors, "query"), &k = *Role(l.tensors, "key"),
             &v = *Role(l.tensors, "value"),
             &o = *Role(l.tensors, "attention_output");
  for (const auto &projection :
       std::vector<std::tuple<const model::TensorRecord *, uint64_t, uint64_t>>{
           {&q, E, Q}, {&k, E, KV}, {&v, E, KV}, {&o, Q, E}}) {
    CanonicalProjectionFacts checked;
    if (!CheckCanonicalProjection(*std::get<0>(projection),
                                  std::get<1>(projection),
                                  std::get<2>(projection), &checked, p.error))
      return false;
  }
  const AttentionValues values{E,
                               Q,
                               KV,
                               KV,
                               Q,
                               q.storage_type,
                               k.storage_type,
                               v.storage_type,
                               o.storage_type,
                               q.byte_size,
                               k.byte_size,
                               v.byte_size,
                               o.byte_size};
  return BuildAttentionConfig(p, values, attention);
}
bool BindOrdinaryDecoderMatrices(Producer &p, const model::LayerDescriptor &l,
                                 uint64_t E, uint64_t Q, uint64_t KV,
                                 ConfigRows &attention, ConfigRows &ffn) {
  return BindOrdinaryAttentionMatrices(p, l, E, Q, KV, attention) &&
         BindFfnProjections(p, l, E, {2, 3, 12, 14, 41}, ffn);
}
bool EmitOrdinaryDecoderBaseFacts(Producer &p, const model::ModelDescriptor &m,
                                  const ConfigurationSettings &s,
                                  std::string_view family_prefix, uint64_t Q,
                                  uint64_t KV,
                                  const OrdinaryEmbeddingFacts &embedding,
                                  const ConfigRows &attention) {
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  const auto QH = m.layers.front().query_heads, KH = m.layers.front().kv_heads;
  const auto prefix = std::string(family_prefix) + ".";
  const auto *spec = model::FindArchitectureSpec(m.family);
  const bool adjacent = spec && spec->rotary == model::DecoderRotary::kAdjacent;
  OrdinaryLayout layout;
  if (!ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &layout,
                             p.error))
    return false;
  const auto history = layout.history_capacity;
  p.Index(prefix + "model.hidden_size", E);
  p.Index(prefix + "model.query_size", Q);
  p.Index(prefix + "model.kv_size", KV);
  p.Index(prefix + "model.vocabulary_size", V);
  p.Index(prefix + "model.layer_count", m.layers.size());
  p.Index(prefix + "model.query_heads", QH);
  p.Index(prefix + "model.kv_heads", KH);
  p.Index(prefix + "model.head_size", H);
  p.Index(prefix + "model.history_capacity", history);
  p.Real(prefix + "model.rms_epsilon", float(m.rms_epsilon));
  p.Real(prefix + "model.rope_log_step",
         float(-2 * std::log(m.rope.base) / m.rope.width));
  // Data follows actual ordinary rotary facts; other policies keep device math.
  if (!adjacent && H == 128 && m.rope.width == H &&
      m.rope.scaling_kind != "yarn")
    p.text << EmitOrdinaryRotaryFrequencies(
        H, float(-2 * std::log(m.rope.base) / m.rope.width));
  // Dense and routed Qwen3 share the same attention command provider. Keep its
  // rotary facts together so an unchanged routed consumer has an explicit plain
  // selection as well; other families retain their own RoPE interfaces.
  if (family_prefix == "loomify") {
    const bool yarn = m.rope.scaling_kind == "yarn";
    p.Index(prefix + "model.rope_yarn", yarn);
    p.Real(prefix + "model.rope_factor",
           yarn ? float(m.rope.scaling_factor) : 1);
    p.Real(prefix + "model.rope_correction_low", yarn ? m.rope.yarn_low : 0);
    p.Real(prefix + "model.rope_correction_high", yarn ? m.rope.yarn_high : 0);
    p.Real(prefix + "model.rope_amplitude", m.rope.scaling_kind == "longrope"
                                                ? m.rope.longrope_amplitude
                                            : yarn ? m.rope.yarn_amplitude
                                                   : 1);
  }
  p.Real(prefix + "model.attention_scale", float(1 / std::sqrt(double(H))));
  p.Index(prefix + "model.embedding_tag", embedding.storage_tag);
  p.Index(prefix + "model.embedding_weight_bytes", embedding.weight_bytes);
  p.Index(prefix + "model.output_weight_bytes",
          Role(m.globals, "output")->byte_size);
  if (family_prefix == "loomify") {
    const auto tag = Role(m.globals, "output")->storage_type;
    const bool canonical_output =
        spec && spec->output.arithmetic == model::ArithmeticMode::kCanonicalQ8;
    const auto arithmetic = tag == 0 || tag == 1 || tag == 30
                                ? model::ArithmeticMode::kOriginalF32
                            : !canonical_output && (tag == 12 || tag == 14)
                                ? model::ArithmeticMode::kCompatibleQ8
                                : model::ArithmeticMode::kCanonicalQ8;
    p.Index("loomify.model.output_arithmetic",
            static_cast<uint64_t>(arithmetic));
    p.Index("loomify.model.output_tag", tag);
    p.Index("loomify.model.tie_word_embeddings", m.output_tied_to_embedding);
  }
  if (family_prefix != "loomify")
    p.Index("runner." + std::string(family_prefix) + ".prefill_token_count",
            s.token_capacity);
  p.Index(prefix + "attention.cache_capacity", s.context_capacity);
  p.Index(prefix + "attention.pool_capacity", layout.pool_capacity);
  p.Index(prefix + "attention.cache_base", layout.cache_base, "offset");
  p.Index(prefix + "attention.map_origin", 2048, "offset");
  p.Index("qwen38.greedy_argmax.output_capacity", V);
  p.OrdinaryPreparation(E, m.layers.size(), KV, history, s.token_capacity,
                        s.context_capacity, layout.pool_capacity,
                        layout.cache_base, 2048);
  p.ProjectionCapacities();
  p.Lookup("loomify.config.layer_attention", attention);
  return true;
}
bool EmitOrdinaryDecoderFacts(Producer &p, const model::ModelDescriptor &m,
                              const ConfigurationSettings &s,
                              std::string_view family_prefix, uint64_t Q,
                              uint64_t KV,
                              const OrdinaryEmbeddingFacts &embedding,
                              const ConfigRows &attention,
                              const ConfigRows &ffn) {
  if (!EmitOrdinaryDecoderBaseFacts(p, m, s, family_prefix, Q, KV, embedding,
                                    attention))
    return false;
  p.Lookup("loomify.config.layer_ffn", ffn);
  return true;
}
namespace {
// Admission mirrors the existing selected routing operation, never a model
// checkpoint name. General expert kernels do not broaden a narrower caller.
bool CheckDecoderRouting(const model::ModelDescriptor &m,
                         const model::ArchitectureSpec &spec,
                         std::string *error) {
  if (!m.routed_experts)
    return Fail(error, "missing routed expert facts");
  const auto &e = *m.routed_experts;
  const auto E = m.embedding_width, F = e.feed_forward_width;
  const auto X = e.expert_count, T = e.experts_per_token;
  bool supported = false;
  switch (spec.routing) {
  case model::DecoderRouting::kNormalizedSoftmax:
    // llm.ffn.rms_routed retains its exact router view and F/X/T operands.
    supported = E == 2048 && F == 768 && X == 128 && T == 8;
    break;
  case model::DecoderRouting::kNormalizedSigmoid:
    // sigmoid_top6_encoded fixes the router; selected_profile bounds F.
    supported = E == 2048 && X == 256 && T == 6 && F >= 512 && F <= 1536 &&
                F % 128 == 0;
    break;
  case model::DecoderRouting::kSelectedLogits:
    // grouped_half.mxfp4_experts_selected has these physical operand views.
    supported = E == 2880 && F == 2880 && X == 32 && T == 4;
    break;
  default:
    break;
  }
  if (!supported || !X || !T || T > X ||
      (spec.shared_experts
           ? (!e.shared_expert_count || !e.shared_feed_forward_width ||
              e.shared_feed_forward_width > 32768 ||
              e.shared_feed_forward_width % 256 ||
              e.shared_feed_forward_width % e.shared_expert_count ||
              !e.leading_dense_layers ||
              e.leading_dense_layers >= m.layers.size())
           : (e.shared_expert_count || e.shared_feed_forward_width ||
              e.leading_dense_layers)))
    return Fail(error, "unsupported selected routing operation geometry");
  return true;
}
bool BindDecoderExpertLayer(Producer &p, const model::LayerDescriptor &l,
                            const model::ModelDescriptor &m,
                            const model::ArchitectureSpec &spec,
                            ConfigRows &dense, ConfigRows &experts,
                            ConfigRows &shared, ConfigRows &routers) {
  const auto &e = *m.routed_experts;
  const auto E = m.embedding_width, F = e.feed_forward_width,
             X = e.expert_count;
  if (l.index < e.leading_dense_layers)
    return l.feed_forward_width && l.feed_forward_width <= 32768 &&
           l.feed_forward_width % 256 == 0 &&
           BindFfnProjections(p, l, E, {2, 3, 6, 7, 8, 12, 13, 14, 20, 23, 41},
                              dense);
  if (((spec.shared_experts || spec.expert_bias) &&
       l.feed_forward_width != F) ||
      !p.Tensor(l.tensors, "expert_router", E, X,
                spec.shared_experts ? std::initializer_list<uint32_t>{0, 30}
                                    : std::initializer_list<uint32_t>{0},
                l.index, 2))
    return false;
  if (spec.expert_bias) {
    if (!p.Tensor(l.tensors, "expert_router_bias", X, 1, {0}, l.index))
      return false;
    for (const auto *role : {"expert_gate", "expert_up", "expert_down"})
      if (!p.TensorShape(l.tensors, role, {E, F, X}, {39}, l.index))
        return false;
    for (const auto *role : {"expert_gate_bias", "expert_up_bias"})
      if (!p.TensorShape(l.tensors, role, {F, X}, {0}, l.index))
        return false;
    if (!p.TensorShape(l.tensors, "expert_down_bias", {E, X}, {0}, l.index))
      return false;
  } else if (!BindExpertMatrices(p, l, E, F, X, experts, {12, 13, 14, 8},
                                 {12, 13, 14, 8}, {12, 13, 14, 8, 6}))
    return false;
  if (spec.shared_experts) {
    const auto &r = *Role(l.tensors, "expert_router");
    AppendRouterRow(routers,
                    {E, X, e.experts_per_token, r.storage_type, r.byte_size});
    FfnValues values;
    if (!BindCanonicalSharedFfn(p, l, E, e.shared_feed_forward_width, &values))
      return false;
    AppendFfnRow(shared, values);
    p.Projection(r, E, X);
  }
  return true;
}
} // namespace
bool EmitArchitecture(const model::ModelDescriptor &m, const std::string &asset,
                      const ConfigurationSettings &s, ConfigurationFacts *out,
                      std::string *error) {
  const auto *spec = model::FindArchitectureSpec(m.family);
  if (!spec || !spec->declarative || !out || asset.empty())
    return Fail(
        error,
        "configuration requires a decoder spec, output and source asset");
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  const auto &layout = spec->layout;
  const bool biased = spec->attention == model::DecoderAttention::kBiased;
  const bool head_norm = spec->attention == model::DecoderAttention::kHeadNorm;
  const bool temperature = spec->rotary == model::DecoderRotary::kTemperature;
  const bool longrope = spec->rotary == model::DecoderRotary::kLongRope;
  const bool adjacent = spec->rotary == model::DecoderRotary::kAdjacent;
  const auto &geometry = spec->geometry;
  const bool routed = spec->ffn == model::FeedForward::kRouted;
  const bool periodic_rope =
      spec->window == model::DecoderWindow::kPeriodicRope;
  const bool independent =
      spec->window == model::DecoderWindow::kIndependentMap;
  const bool alternating = spec->window == model::DecoderWindow::kAlternating;
  const bool variable_rope = spec->window == model::DecoderWindow::kBooleanMap;
  const bool periodic = spec->window == model::DecoderWindow::kPeriodicNoRope;
  const bool yarn = m.rope.scaling_kind == "yarn";
  if (m.layers.empty() || m.layers.size() > 64 ||
      (!adjacent && !m.training_context) || E < geometry.hidden_min ||
      E > 32768 || E % geometry.hidden_multiple || !V ||
      V > geometry.vocabulary_limit ||
      (H != geometry.head_width && H != geometry.alternate_head_width &&
       !(biased && H == 64)) ||
      m.value_head_width != H || m.ssm || m.short_convolution ||
      (spec->tied_output_required && !m.output_tied_to_embedding) ||
      (routed != bool(m.routed_experts)) || m.low_rank_attention ||
      (!longrope && (!m.rope.width || m.rope.width > H || m.rope.width % 2 ||
                     (!variable_rope && m.rope.width != H))) ||
      (!yarn && !longrope && !periodic_rope && m.rope.scaling_factor != 1) ||
      (!longrope && m.rope.scaling_kind != "none" &&
       m.rope.scaling_kind != "linear" && !yarn) ||
      (yarn && (spec->rotary == model::DecoderRotary::kPlain || adjacent)) ||
      !PositiveF32(m.rms_epsilon) || !PositiveF32(m.rope.base) ||
      m.rope.base < 1)
    return Fail(error, "unsupported decoder geometry or rotary policy");
  if (periodic_rope &&
      (!PositiveF32(m.rope.scaling_factor) ||
       (m.rope.scaling_kind == "none" && m.rope.scaling_factor != 1)))
    return Fail(error, "invalid local/global rotary factor");
  if (routed && !CheckDecoderRouting(m, *spec, error))
    return false;
  if (longrope &&
      (H != 128 || m.rope.width != 96 || m.rope.original_context != 4096 ||
       m.rope.scaling_kind != "longrope" || m.rope.base <= 1 ||
       !PositiveF32(m.rope.longrope_amplitude)))
    return Fail(error, "unsupported LongRoPE factor geometry");
  if (yarn &&
      (!PositiveF32(m.rope.scaling_factor) || m.rope.base <= 1 ||
       (!routed && !m.rope.original_context) ||
       !PositiveF32(m.rope.yarn_amplitude) || !std::isfinite(m.rope.yarn_low) ||
       !std::isfinite(m.rope.yarn_high) || m.rope.yarn_low < 0 ||
       m.rope.yarn_low > m.rope.yarn_high || m.rope.yarn_high > H - 1))
    return Fail(error, "unsupported resolved YaRN facts");
  if (temperature) {
    const auto scale = m.attention_temperature_scale;
    if (!yarn || float(m.rope.base) <= 1 || !m.rope.original_context ||
        m.rope.original_context > uint64_t(INT64_MAX) ||
        !PositiveF32(m.rope.yarn_beta_fast) ||
        !PositiveF32(m.rope.yarn_beta_slow) ||
        m.rope.yarn_beta_fast < m.rope.yarn_beta_slow ||
        !std::isfinite(scale) || scale < 0 ||
        (scale != 0 && !PositiveF32(scale)))
      return Fail(error,
                  "unsupported resolved adjacent YaRN temperature inputs");
    // A clamped ramp blends 1 and 1/factor. This sufficient F32 envelope
    // bounds its frequency and phase independently of the input activations.
    const float inverse = 1.0f / float(m.rope.scaling_factor);
    const float frequency_bound = 1.0f + inverse;
    const volatile float phase_bound =
        float(s.context_capacity) * frequency_bound;
    if (!std::isfinite(inverse) || !std::isfinite(frequency_bound) ||
        !std::isfinite(phase_bound))
      return Fail(error, "adjacent YaRN frequency/phase exceeds F32 bounds");
    const auto bucket = (s.context_capacity - 1) / m.rope.original_context;
    const float argument = float(bucket + 1);
    const float logarithm = std::log(argument);
    const volatile float term = float(scale) * logarithm;
    const float bound = 1.0f + term;
    if (!std::isfinite(logarithm) || !std::isfinite(term) ||
        !std::isfinite(bound))
      return Fail(error, "attention temperature exceeds F32 bounds");
  }
  if (spec->vision != model::TextVision::kNone &&
      !ValidateTextOnlyVisionFacts(
          m, spec->vision == model::TextVision::kInterleavedSections, error))
    return false;
  if (spec->vision == model::TextVision::kNone && m.vision_language)
    return Fail(error, "unexpected text-only vision facts");
  const auto QH = m.layers.front().query_heads, KH = m.layers.front().kv_heads;
  AttentionSizes sizes;
  if (!QH || QH > geometry.query_heads_limit || !KH || KH > QH || QH % KH ||
      !ComputeAttentionSizes(QH, KH, H, H, &sizes, nullptr) ||
      sizes.query_width > 32768 ||
      (layout.qkv_role && (sizes.query_width < 256 || sizes.query_width % 256 ||
                           sizes.key_width < 256 || sizes.key_width % 256)))
    return Fail(error, "unsupported decoder attention head geometry");
  std::set<std::string> global_roles{"token_embedding", "output_norm",
                                     "output"};
  if (adjacent)
    global_roles.insert("rope_frequencies");
  if (longrope)
    global_roles.insert({"rope_factors_short", "rope_factors_long"});
  for (const auto &binding : m.globals)
    if (!global_roles.count(binding.role))
      return Fail(error,
                  "unexpected decoder global tensor role: " + binding.role);
  std::set<std::string> roles{"input_norm", "post_norm", "attention_output",
                              "ffn_down"};
  if (layout.qkv_role)
    roles.insert(layout.qkv_role);
  else
    roles.insert({"query", "key", "value"});
  if (layout.fused_ffn)
    roles.insert("gate_up");
  else
    roles.insert({"ffn_gate", "ffn_up"});
  if (layout.sandwich_norm)
    roles.insert({"attention_post_norm", "ffn_post_norm"});
  if (head_norm)
    roles.insert({"query_norm", "key_norm"});
  if (biased)
    roles.insert({"query_bias", "key_bias", "value_bias"});
  if (layout.gate != model::AttentionGate::kNone)
    roles.insert("attention_gate");
  if (layout.attention_sink)
    roles.insert("attention_sink");
  if (layout.output_bias)
    roles.insert("attention_output_bias");
  if (routed)
    roles.insert({"expert_router", "expert_gate", "expert_up", "expert_down"});
  if (spec->shared_experts)
    roles.insert({"shared_gate", "shared_up", "shared_down"});
  if (spec->expert_bias)
    roles.insert({"expert_router_bias", "expert_gate_bias", "expert_up_bias",
                  "expert_down_bias"});
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (!p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, &embedding) ||
      !p.CanonicalProjection(m.globals, "output", E, V, {}, &output) ||
      !p.Tensor(m.globals, "output_norm", E, 1, {0}))
    return false;
  // Canonical admission above owns encoded input bounds. The selected
  // compatible Q6 head retains its smaller output domain than canonical Q6.
  if (output.storage_tag == 14 &&
      spec->output.arithmetic != model::ArithmeticMode::kCanonicalQ8 &&
      V > 262144)
    return Fail(error, "unsupported compatible output projection geometry");
  const auto frequency_count = std::count_if(
      m.globals.begin(), m.globals.end(),
      [](const auto &binding) { return binding.role == "rope_frequencies"; });
  if (adjacent && (frequency_count > 1 ||
                   (frequency_count &&
                    !p.Tensor(m.globals, "rope_frequencies", H / 2, 1, {0}))))
    return Fail(error, "invalid optional adjacent rotary frequency tensor");
  const bool long_factors =
      longrope && s.context_capacity > m.rope.original_context;
  if (longrope &&
      !p.Tensor(m.globals,
                long_factors ? "rope_factors_long" : "rope_factors_short",
                m.rope.width / 2, 1, {0}))
    return false;
  // Matrix Q4/Q6 bulk uses scaled-F16 columns; canonical row operations have
  // their larger encoded-format bounds. Keep this selected-operation boundary.
  const auto matrix_output_fits = [&](uint32_t tag, uint64_t columns) {
    return s.token_capacity <= 16 || (tag != 12 && tag != 14) ||
           columns <= 32768;
  };
  ConfigRows attention, ffn, gates, windows, experts, shared, routers;
  double local_rope_base = 0;
  std::vector<LayerRotaryFacts> rotary;
  const auto local_window = m.layers.front().attention_window;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto F = l.feed_forward_width;
    // Adjacent rotary uses the model base, not per-layer NeoX overrides.
    const auto base = adjacent ? m.rope.base : l.rope_base;
    const bool enabled =
        independent ? l.rope_enabled
                    : !spec->no_rope_interval || periodic_rope || alternating ||
                          (i + 1) % spec->no_rope_interval != 0;
    const auto rw = variable_rope ? (l.rope_width ? l.rope_width : m.rope.width)
                                  : m.rope.width;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        (!adjacent && !l.attention_ordinal) ||
        (l.attention_ordinal && *l.attention_ordinal != i) ||
        l.recurrent_ordinal || l.convolution_ordinal || l.query_heads != QH ||
        l.kv_heads != KH || (!routed && (!F || F > 32768 || F % 256)) ||
        l.rope_enabled != enabled || !PositiveF32(base) || base < 1 ||
        (!variable_rope && !periodic_rope && base != m.rope.base) || !rw ||
        rw > H || rw % 2 ||
        ((!periodic_rope && !alternating && spec->no_rope_interval)
             ? l.rope_width != (enabled ? H : 0)
             : (!variable_rope && l.rope_width && l.rope_width != rw)) ||
        l.attention_window > 262144 ||
        (spec->window == model::DecoderWindow::kNone && l.attention_window) ||
        (spec->window == model::DecoderWindow::kUniform && l.attention_window &&
         l.attention_window < s.context_capacity) ||
        (periodic && (!local_window ||
                      l.attention_window != (enabled ? local_window : 0))) ||
        (alternating && (!local_window ||
                         l.attention_window !=
                             (i % spec->no_rope_interval ? 0 : local_window))))
      return Fail(error, "unsupported decoder layer identity or geometry");
    if (periodic_rope) {
      if (l.attention_window) {
        if (local_rope_base && local_rope_base != l.rope_base)
          return Fail(error, "inconsistent local rotary bases");
        local_rope_base = l.rope_base;
      } else if (l.rope_base != m.rope.base)
        return Fail(error, "inconsistent global rotary base");
    }
    for (const auto &binding : l.tensors)
      if (!roles.count(binding.role))
        return Fail(error,
                    "unexpected decoder layer tensor role: " + binding.role);
    for (const char *role : {"input_norm", "post_norm"})
      if (!p.Tensor(l.tensors, role, E, 1, {0}, i))
        return false;
    if (layout.sandwich_norm)
      for (const char *role : {"attention_post_norm", "ffn_post_norm"})
        if (!p.Tensor(l.tensors, role, E, 1, {0}, i))
          return false;
    if ((head_norm && !BindQkNorms(p, l, H, H)) ||
        (biased && !BindQkvBiases(p, l, sizes.query_width, sizes.key_width,
                                  sizes.value_width)))
      return false;
    if ((layout.attention_sink &&
         !p.Tensor(l.tensors, "attention_sink", QH, 1, {0}, i)) ||
        (layout.output_bias &&
         !p.Tensor(l.tensors, "attention_output_bias", E, 1, {0}, i)))
      return false;
    if (layout.qkv_role) {
      const auto *qkv = Role(l.tensors, layout.qkv_role);
      if (!qkv ||
          (!layout.canonical_qkv &&
           !matrix_output_fits(qkv->storage_type,
                               sizes.query_width + 2 * sizes.key_width)))
        return Fail(error, "unsupported fused QKV matrix output geometry");
      if (!BindFusedQkvMatrices(p, l, E, sizes, layout.qkv_role, attention))
        return false;
    } else if (!BindCanonicalAttentionMatrices(p, l, E, sizes, attention))
      return false;
    if (routed) {
      if (!BindDecoderExpertLayer(p, l, m, *spec, ffn, experts, shared,
                                  routers))
        return false;
    } else if (layout.fused_ffn) {
      CanonicalProjectionFacts gu, down;
      if (!p.CanonicalProjection(l.tensors, "gate_up", E, 2 * F, i, &gu) ||
          !p.CanonicalProjection(l.tensors, "ffn_down", F, E, i, &down) ||
          !BuildFusedFfnConfig(p,
                               {E, F, gu.storage_tag, down.storage_tag,
                                gu.weight_bytes, down.weight_bytes},
                               ffn))
        return false;
      if (!matrix_output_fits(gu.storage_tag, 2 * F))
        return Fail(error, "unsupported fused FFN matrix output geometry");
    } else if (!BindCanonicalFfnProjections(p, l, E, ffn))
      return false;
    if (layout.gate != model::AttentionGate::kNone) {
      CanonicalProjectionFacts gate;
      const auto width = layout.gate == model::AttentionGate::kPerHead
                             ? QH
                             : sizes.query_width;
      if (!p.CanonicalProjection(l.tensors, "attention_gate", E, width, i,
                                 &gate))
        return false;
      gates.push_back({gate.storage_tag, gate.weight_bytes});
    }
    if (periodic || periodic_rope)
      windows.push_back(
          {l.attention_window, periodic_rope ? (l.attention_window ? 1u : 0u)
                               : enabled     ? 1u
                                             : 0u});
    if (alternating)
      windows.push_back({l.attention_window});
    if (independent)
      windows.push_back({l.attention_window, enabled ? H / 2 : 0});
    if ((!periodic_rope && !alternating && spec->no_rope_interval) ||
        variable_rope)
      rotary.push_back({l.attention_window, enabled ? rw : 0,
                        enabled ? float(-2 * std::log(l.rope_base) / rw) : 0});
  }
  if (!EmitOrdinaryDecoderBaseFacts(p, m, s, "loomify", sizes.query_width,
                                    sizes.key_width, embedding, attention))
    return false;
  if (!routed)
    p.Lookup("loomify.config.layer_ffn", ffn);
  else {
    if (!experts.empty())
      p.Lookup("loomify.config.layer_experts", experts);
    if (!ffn.empty())
      p.Lookup("loomify.config.layer_dense_ffn", ffn);
    if (!shared.empty())
      p.Lookup("loomify.config.layer_shared_ffn", shared);
    if (!routers.empty())
      p.Lookup("loomify.config.layer_router", routers);
    const auto &e = *m.routed_experts;
    p.Index("loomify.model.leading_dense_layers", e.leading_dense_layers);
    p.Index("loomify.model.expert_count", e.expert_count);
    p.Index("loomify.model.expert_width", e.feed_forward_width);
    p.Index("loomify.model.experts_per_token", e.experts_per_token);
  }
  if (spec->sqrt_embedding)
    p.Real("loomify.model.embedding_scale", float(std::sqrt(double(E))));
  if (periodic_rope) {
    if (!local_rope_base)
      local_rope_base = m.rope.base;
    p.Real("loomify.model.rope_log_step_local",
           float(-2 * std::log(local_rope_base) / H));
    p.Real("loomify.model.rope_log_step_global",
           float(-2 * std::log(m.rope.base) / H));
    p.Real("loomify.model.rope_factor_global", float(m.rope.scaling_factor));
  }
  if (adjacent) {
    p.Index("loomify.model.has_rope_frequencies", frequency_count != 0);
    p.Real("loomify.model.rotary_step",
           float(std::pow(m.rope.base, -2.0 / double(m.rope.width))));
  }
  if (!rotary.empty())
    p.LayerRotaryLookup(rotary);
  if (!gates.empty())
    p.Lookup(layout.gate == model::AttentionGate::kPerHead
                 ? "loomify.config.layer_attention_gate"
                 : "loomify.config.layer_gate",
             gates);
  if (!windows.empty())
    p.Lookup("loomify.config.layer_window", windows);
  if (longrope) {
    p.Index("loomify.model.long_rope", long_factors);
  }
  if (spec->output.cap) {
    p.Real("loomify.model.post_epsilon", float(spec->output.post_epsilon));
    p.Real("loomify.model.logit_scale", float(spec->output.scale));
    p.Real("loomify.model.logit_cap", float(spec->output.cap));
  }
  if (temperature) {
    p.Real("loomify.model.temperature_scale",
           float(m.attention_temperature_scale));
    p.Index("loomify.model.temperature_original_context",
            m.rope.original_context);
  }
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
