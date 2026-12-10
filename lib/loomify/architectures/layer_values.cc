// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/configuration_internal.h"
namespace hrx::loomify_gguf::internal {
namespace {
void RecordFfn(Producer &p, const FfnValues &v) {
  p.Projection(v.gate_tag, v.hidden_width, v.intermediate_width);
  p.Projection(v.up_tag, v.hidden_width, v.intermediate_width);
  p.Projection(v.down_tag, v.intermediate_width, v.hidden_width);
}
} // namespace
void AppendFfnRow(ConfigRows &rows, const FfnValues &v) {
  rows.push_back({v.intermediate_width, v.gate_tag, v.up_tag, v.down_tag,
                  v.gate_bytes, v.up_bytes, v.down_bytes});
}
bool BuildFfnConfig(Producer &p, const FfnValues &v, ConfigRows &rows) {
  AppendFfnRow(rows, v);
  RecordFfn(p, v);
  return true;
}
void AppendFfnFormatsRow(ConfigRows &rows, const FfnValues &v) {
  rows.push_back({v.gate_tag, v.up_tag, v.down_tag, v.gate_bytes, v.up_bytes,
                  v.down_bytes});
}
bool BuildFfnFormatsConfig(Producer &p, const FfnValues &v, ConfigRows &rows) {
  AppendFfnFormatsRow(rows, v);
  RecordFfn(p, v);
  return true;
}
namespace {
// Two named entrypoints select admission; callers pass no mode flags.
bool BindSharedFfnImpl(Producer &p, const model::LayerDescriptor &layer,
                       uint64_t hidden, uint64_t width, FfnValues *values,
                       std::initializer_list<uint32_t> formats,
                       bool canonical) {
  if (!values)
    return Fail(p.error, "shared FFN requires output values");
  const uint32_t rank = canonical ? 2 : 0;
  if (!p.Tensor(layer.tensors, "shared_gate", hidden, width, formats,
                layer.index, rank) ||
      !p.Tensor(layer.tensors, "shared_up", hidden, width, formats, layer.index,
                rank) ||
      !p.Tensor(layer.tensors, "shared_down", width, hidden, formats,
                layer.index, rank))
    return false;
  const auto &gate = *Role(layer.tensors, "shared_gate");
  const auto &up = *Role(layer.tensors, "shared_up");
  const auto &down = *Role(layer.tensors, "shared_down");
  if (canonical) {
    CanonicalProjectionFacts checked;
    if (!CheckCanonicalProjection(gate, hidden, width, &checked, p.error) ||
        !CheckCanonicalProjection(up, hidden, width, &checked, p.error) ||
        !CheckCanonicalProjection(down, width, hidden, &checked, p.error))
      return false;
  }
  const FfnValues checked{hidden,
                          width,
                          gate.storage_type,
                          up.storage_type,
                          down.storage_type,
                          gate.byte_size,
                          up.byte_size,
                          down.byte_size};
  RecordFfn(p, checked);
  *values = checked;
  return true;
}
} // namespace

bool BindSharedFfn(Producer &p, const model::LayerDescriptor &layer,
                   uint64_t hidden, uint64_t width, FfnValues *values,
                   std::initializer_list<uint32_t> formats) {
  return BindSharedFfnImpl(p, layer, hidden, width, values, formats, false);
}

bool BindCanonicalSharedFfn(Producer &p, const model::LayerDescriptor &layer,
                            uint64_t hidden, uint64_t width, FfnValues *values,
                            std::initializer_list<uint32_t> formats) {
  return BindSharedFfnImpl(p, layer, hidden, width, values, formats, true);
}

void AppendAttentionRow(ConfigRows &rows, const AttentionValues &v) {
  rows.push_back({v.query_tag, v.key_tag, v.value_tag, v.output_tag,
                  v.query_bytes, v.key_bytes, v.value_bytes, v.output_bytes});
}
bool BuildAttentionConfig(Producer &p, const AttentionValues &v,
                          ConfigRows &rows) {
  AppendAttentionRow(rows, v);
  p.Projection(v.query_tag, v.hidden_width, v.query_width);
  p.Projection(v.key_tag, v.hidden_width, v.key_width);
  p.Projection(v.value_tag, v.hidden_width, v.value_width);
  p.Projection(v.output_tag, v.output_input_width, v.hidden_width);
  return true;
}
bool BuildFusedFfnConfig(Producer &p, const FusedFfnValues &v,
                         ConfigRows &rows) {
  uint64_t fused;
  if (!Product(2, v.intermediate_width, &fused))
    return Fail(p.error, "overflowing fused FFN width");
  rows.push_back({v.intermediate_width, v.gate_up_tag, v.down_tag,
                  v.gate_up_bytes, v.down_bytes});
  p.Projection(v.gate_up_tag, v.hidden_width, fused);
  p.Projection(v.down_tag, v.intermediate_width, v.hidden_width);
  return true;
}
bool BindFusedQkvMatrices(Producer &p, const model::LayerDescriptor &layer,
                          uint64_t hidden, const AttentionSizes &sizes,
                          const char *qkv_role, ConfigRows &rows,
                          std::initializer_list<uint32_t> qkv_formats,
                          std::initializer_list<uint32_t> output_formats) {
  uint64_t fused;
  if (!Sum(sizes.query_width, sizes.key_width, &fused) ||
      !Sum(fused, sizes.value_width, &fused))
    return Fail(p.error, "overflowing fused QKV width");
  if (!qkv_role || !*qkv_role)
    return Fail(p.error, "fused QKV requires a tensor role");
  if (!p.Tensor(layer.tensors, qkv_role, hidden, fused, qkv_formats,
                layer.index, 2) ||
      !p.Tensor(layer.tensors, "attention_output", sizes.output_input_width,
                hidden, output_formats, layer.index, 2))
    return false;
  CanonicalProjectionFacts qkv, output;
  if (!CheckCanonicalProjection(*Role(layer.tensors, qkv_role), hidden, fused,
                                &qkv, p.error) ||
      !CheckCanonicalProjection(*Role(layer.tensors, "attention_output"),
                                sizes.output_input_width, hidden, &output,
                                p.error))
    return false;
  rows.push_back({qkv.storage_tag, output.storage_tag, qkv.weight_bytes,
                  output.weight_bytes});
  p.Projection(qkv.storage_tag, hidden, fused);
  p.Projection(output.storage_tag, sizes.output_input_width, hidden);
  return true;
}
bool BuildLowRankAttentionConfig(Producer &p, const LowRankAttentionValues &v,
                                 ConfigRows &rows) {
  rows.push_back({v.query_a_tag, v.query_a_bytes, v.query_b_tag,
                  v.query_b_bytes, v.kv_a_tag, v.kv_a_bytes, v.kv_b_tag,
                  v.kv_b_bytes, v.output_tag, v.output_bytes});
  p.Projection(v.query_a_tag, v.hidden_width, v.query_rank);
  p.Projection(v.query_b_tag, v.query_rank, v.query_projection_width);
  p.Projection(v.kv_a_tag, v.hidden_width, v.kv_a_width);
  p.Projection(v.kv_b_tag, v.kv_rank, v.kv_b_width);
  p.Projection(v.output_tag, v.output_input_width, v.hidden_width);
  return true;
}
bool BuildGdnProjectionConfig(Producer &p, const GdnProjectionValues &v,
                              ConfigRows &rows) {
  rows.push_back({v.qkv_tag, v.gate_tag, v.alpha_tag, v.beta_tag, v.output_tag,
                  v.qkv_bytes, v.gate_bytes, v.alpha_bytes, v.beta_bytes,
                  v.output_bytes});
  p.Projection(v.qkv_tag, v.hidden_width, v.qkv_width);
  p.Projection(v.gate_tag, v.hidden_width, v.value_width);
  p.Projection(v.alpha_tag, v.hidden_width, v.value_heads);
  p.Projection(v.beta_tag, v.hidden_width, v.value_heads);
  p.Projection(v.output_tag, v.value_width, v.hidden_width);
  return true;
}
bool BindCanonicalShortConv(Producer &p, const model::LayerDescriptor &layer,
                            uint64_t hidden, uint64_t taps, ConfigRows &rows) {
  CanonicalProjectionFacts in, out;
  if (!p.Tensor(layer.tensors, "convolution", taps, hidden, {0}, layer.index) ||
      !p.CanonicalProjection(layer.tensors, "convolution_input", hidden,
                             3 * hidden, layer.index, &in) ||
      !p.CanonicalProjection(layer.tensors, "convolution_output", hidden,
                             hidden, layer.index, &out))
    return false;
  rows.push_back(
      {in.storage_tag, in.weight_bytes, out.storage_tag, out.weight_bytes});
  return true;
}
bool BindExpertMatrices(Producer &p, const model::LayerDescriptor &layer,
                        uint64_t hidden, uint64_t width, uint64_t experts,
                        ConfigRows &rows,
                        std::initializer_list<uint32_t> gate_formats,
                        std::initializer_list<uint32_t> up_formats,
                        std::initializer_list<uint32_t> down_formats) {
  if (!p.TensorShape(layer.tensors, "expert_gate", {hidden, width, experts},
                     gate_formats, layer.index) ||
      !p.TensorShape(layer.tensors, "expert_up", {hidden, width, experts},
                     up_formats, layer.index) ||
      !p.TensorShape(layer.tensors, "expert_down", {width, hidden, experts},
                     down_formats, layer.index))
    return false;
  const auto &gate = *Role(layer.tensors, "expert_gate");
  const auto &up = *Role(layer.tensors, "expert_up");
  const auto &down = *Role(layer.tensors, "expert_down");
  rows.push_back({gate.storage_type, up.storage_type, down.storage_type,
                  gate.byte_size, up.byte_size, down.byte_size});
  return true;
}
void AppendRouterRow(ConfigRows &rows, const RouterValues &v) {
  rows.push_back({v.tag, v.bytes});
}
void AppendFusedExpertRow(ConfigRows &rows, const FusedExpertValues &v) {
  rows.push_back({v.gate_up_tag, v.down_tag, v.gate_up_bytes, v.down_bytes});
}
bool BindQkvBiases(Producer &p, const model::LayerDescriptor &l, uint64_t query,
                   uint64_t key, uint64_t value) {
  return p.Tensor(l.tensors, "query_bias", query, 1, {0}, l.index) &&
         p.Tensor(l.tensors, "key_bias", key, 1, {0}, l.index) &&
         p.Tensor(l.tensors, "value_bias", value, 1, {0}, l.index);
}
bool BindQkNorms(Producer &p, const model::LayerDescriptor &l, uint64_t query,
                 uint64_t key) {
  return p.Tensor(l.tensors, "query_norm", query, 1, {0}, l.index) &&
         p.Tensor(l.tensors, "key_norm", key, 1, {0}, l.index);
}
} // namespace hrx::loomify_gguf::internal
