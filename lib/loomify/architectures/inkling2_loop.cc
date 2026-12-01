// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/inkling2_loop.h"
#include "lib/loomify/configuration_internal.h"
#include <map>
#include <set>
#include <tuple>

namespace hrx::loomify_gguf::internal {
bool EmitInkling2Loop(const model::ModelDescriptor &m, const std::string &asset,
                      const ConfigurationSettings &s, ConfigurationFacts *out,
                      std::string *error) {
  if (!out || asset.empty())
    return Fail(error,
                "Inkling configuration requires output and source asset");
  if (m.family != "inkling2_loop" || !m.inkling2 || !m.routed_experts ||
      m.layers.size() != 24 || m.stored_layer_count != 24 ||
      m.embedding_width != 2304 || m.vocabulary_size != 200058 ||
      m.key_head_width != 128 || m.value_head_width != 128 || m.rope.width ||
      m.rope.scaling_kind != "none" || !PositiveF32(m.rms_epsilon) || m.ssm ||
      m.short_convolution || m.low_rank_attention || m.vision_language ||
      m.decision || m.output_tied_to_embedding || !s.token_capacity ||
      s.token_capacity > 512 || s.context_capacity < s.token_capacity ||
      s.context_capacity > 4096)
    return Fail(error, "unsupported Inkling numerical profile or capacities");
  const auto &f = *m.inkling2;
  const auto &e = *m.routed_experts;
  if (f.padded_vocabulary_size != 201024 || f.relative_width != 16 ||
      f.relative_extent != 1024 || f.convolution_taps != 4 ||
      f.residual_block_layers != 6 || f.loop_start != 6 || f.loop_end != 18 ||
      f.loop_passes != 3 || f.loop_gate_rank != 64 ||
      f.log_scale_floor != 8192 ||
      float(f.qk_clip) != float(22.627416610717773) || f.relative_clip != 8 ||
      float(f.log_scale_alpha) != float(.1) || f.expert_weights_scale != 8 ||
      f.situ_beta != 4 || f.situ_linear_beta != 25 ||
      f.final_logit_softcap != 30 || e.expert_count != 128 ||
      e.experts_per_token != 8 || e.feed_forward_width != 1152 ||
      e.shared_expert_count || e.shared_feed_forward_width ||
      e.leading_dense_layers)
    return Fail(error, "unsupported Inkling loop, attention or expert facts");
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  if (m.globals.size() != 5 ||
      !p.TensorShape(m.globals, "token_embedding", {2304, 201024}, {8}) ||
      !p.TensorShape(m.globals, "embedding_norm", {2304}, {0}) ||
      !p.TensorShape(m.globals, "output", {2304, 201024}, {8}) ||
      !p.TensorShape(m.globals, "output_norm", {2304}, {0}) ||
      !p.TensorShape(m.globals, "output_residual_query", {2304}, {0}))
    return Fail(error, "unsupported Inkling global bindings");
  using ConfigRows = std::vector<std::vector<uint64_t>>;
  using Shape = std::vector<uint64_t>;
  std::map<std::string, Shape> common = {
      {"query", {2304, 3072}},
      {"key", {2304, 1024}},
      {"value", {2304, 1024}},
      {"attention_output", {3072, 2304}},
      {"attention_gate", {2304, 3072}},
      {"query_clip", {128, 24}},
      {"relative_projection", {2304, 384}},
      {"relative_table", {16, 1024}},
      {"relative_clip", {16, 24}},
      {"sink_projection", {2304, 24}},
      {"key_convolution", {4, 1024}},
      {"value_convolution", {4, 1024}},
      {"attention_post_convolution", {4, 2304}},
      {"ffn_post_convolution", {4, 2304}},
      {"ffn_norm", {2304}},
      {"ffn_residual_query", {2304}},
      {"expert_router", {2304, 128}},
      {"expert_correction_bias", {128}},
      {"expert_gate_up", {2304, 2304, 128}},
      {"expert_down", {1152, 2304, 128}}};
  const std::set<std::string> quantized = {
      "query",          "key",
      "value",          "attention_output",
      "attention_gate", "relative_projection"};
  std::map<std::string, ConfigRows> projections;
  ConfigRows windows;
  for (uint32_t i = 0; i < 24; ++i) {
    const auto &l = m.layers[i];
    const bool local = i % 6 != 5;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.attention_ordinal != i || l.recurrent_ordinal ||
        l.convolution_ordinal || l.query_heads != 24 || l.kv_heads != 8 ||
        l.feed_forward_width != 1152 ||
        l.attention_window != (local ? 1024u : 0u) || l.rope_enabled ||
        l.rope_width)
      return Fail(error, "unsupported Inkling physical layer facts");
    auto shapes = common;
    if (local) {
      shapes["input_norm"] = {2304};
      if (i)
        shapes["attention_residual_query"] = {2304};
    } else {
      for (const auto *role :
           {"query_input_norm", "key_input_norm", "value_input_norm"})
        shapes[role] = {2304};
      shapes["attention_residual_query"] = {2304, 3};
      shapes["key_dynamic_convolution"] = {2304, 32};
      shapes["value_dynamic_convolution"] = {2304, 32};
    }
    if (i < 20) {
      shapes["expert_gate_up_scale"] = {128};
      shapes["expert_down_scale"] = {128};
    }
    if (i >= 6 && i < 18) {
      shapes["loop_message_query"] = {2304, 4};
      for (const auto *kind : {"q", "k", "v", "ffn"}) {
        const auto prefix = std::string("loop_") + kind;
        shapes[prefix + "_down"] = {4608, 64};
        shapes[prefix + "_gain"] = {64, 2304};
        shapes[prefix + "_forget"] = {64, 2304};
      }
    }
    if (l.tensors.size() != shapes.size())
      return Fail(error, "Inkling requires exact physical layer roles");
    for (const auto &entry : shapes) {
      const auto &role = entry.first;
      const auto &shape = entry.second;
      const auto *t = Role(l.tensors, role);
      const uint32_t tag = quantized.count(role) ? 8
                           : role == "sink_projection" ||
                                   role == "key_dynamic_convolution" ||
                                   role == "value_dynamic_convolution"
                               ? 30
                           : role == "expert_gate_up" || role == "expert_down"
                               ? (i < 20 ? 40 : 8)
                               : 0;
      // TensorShape takes an initializer list; keep original rank explicit.
      const auto bind = [&]() {
        if (shape.size() == 1)
          return p.TensorShape(l.tensors, role, {shape[0]}, {tag}, i);
        if (shape.size() == 2)
          return p.TensorShape(l.tensors, role, {shape[0], shape[1]}, {tag}, i);
        return p.TensorShape(l.tensors, role, {shape[0], shape[1], shape[2]},
                             {tag}, i);
      };
      if (!t || !bind())
        return false;
      if (shape.size() == 2) {
        projections[role].resize(24, {0, 0});
        projections[role][i] = {tag, t->byte_size};
        if (tag == 8 || tag == 30)
          p.Projection(*t, shape[0], shape[1]);
      }
      if (role == "expert_gate_up" || role == "expert_down") {
        projections[role].resize(24, {0, 0});
        projections[role][i] = {tag, t->byte_size};
      }
    }
    windows.push_back({local ? 1024u : 0u});
  }
  std::vector<std::tuple<uint32_t, uint64_t, uint64_t>> ranges;
  for (const auto &[name, t] : p.identities)
    ranges.push_back(
        {t.source_member, t.absolute_offset, t.absolute_offset + t.byte_size});
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (std::get<0>(ranges[i - 1]) == std::get<0>(ranges[i]) &&
        std::get<2>(ranges[i - 1]) > std::get<1>(ranges[i]))
      return Fail(error, "overlapping Inkling tensor ranges");
  for (const auto &[name, value] :
       std::vector<std::pair<const char *, uint64_t>>{
           {"hidden_size", 2304},
           {"vocabulary_size", 200058},
           {"padded_vocabulary_size", 201024},
           {"layer_count", 24},
           {"logical_layer_count", 48},
           {"query_heads", 24},
           {"kv_heads", 8},
           {"query_size", 3072},
           {"kv_size", 1024},
           {"head_size", 128},
           {"relative_width", 16},
           {"relative_extent", 1024},
           {"expert_count", 128},
           {"experts_per_token", 8},
           {"expert_hidden_size", 1152},
           {"loop_gate_rank", 64},
           {"loop_start", 6},
           {"loop_end", 18},
           {"loop_passes", 3},
           {"embedding_weight_bytes",
            Role(m.globals, "token_embedding")->byte_size},
           {"output_weight_bytes", Role(m.globals, "output")->byte_size}})
    p.Index(std::string("inkling2.model.") + name, value);
  OrdinaryLayout layout;
  if (!ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &layout,
                             error))
    return false;
  const auto history = layout.history_capacity;
  const auto pool = layout.pool_capacity;
  // Native storage keeps row-private views and recurrent slots in one private
  // interval. Put convolution history before paged KV, as in other recurrent
  // ordinary families, so that interval never encloses cache planes.
  const auto history_origin = (layout.cache_base + 255) / 256 * 256;
  const auto base = history_origin + 3833856;
  p.Index("runner.inkling2.prefill_token_count", s.token_capacity);
  p.Index("inkling2.attention.cache_capacity", s.context_capacity);
  p.Index("inkling2.attention.pool_capacity", pool);
  p.Index("inkling2.attention.cache_base", base, "offset");
  p.Index("inkling2.attention.map_origin", 2048, "offset");
  p.Index("inkling2.convolution.history_base", history_origin, "offset");
  p.Index("inkling2.convolution.slot_bytes", 79872, "offset");
  p.Index("inkling2.model.log_scale_floor", f.log_scale_floor);
  p.Real("inkling2.model.rms_epsilon", float(m.rms_epsilon));
  p.Real("inkling2.model.qk_clip", float(f.qk_clip));
  p.Real("inkling2.model.relative_clip", float(f.relative_clip));
  p.Real("inkling2.model.log_scale_alpha", float(f.log_scale_alpha));
  p.Real("inkling2.model.expert_weights_scale", float(f.expert_weights_scale));
  p.Real("inkling2.model.situ_beta", float(f.situ_beta));
  p.Real("inkling2.model.situ_linear_beta", float(f.situ_linear_beta));
  p.Real("inkling2.model.final_logit_softcap", float(f.final_logit_softcap));
  p.OrdinaryPreparation(2304, 48, 1024, history, s.token_capacity,
                        s.context_capacity, pool, base, 2048, history_origin,
                        3833856);
  p.Projection(*Role(m.globals, "output"), 2304, 201024);
  p.ProjectionCapacities();
  p.Index("qwen38.greedy_argmax.output_capacity", 201024);
  p.Lookup("loomify.config.inkling2_window", windows);
  for (const auto &[role, rows] : projections)
    p.Lookup("loomify.config.inkling2_" + role, rows);
  p.facts.source = p.text.str();
  *out = std::move(p.facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
