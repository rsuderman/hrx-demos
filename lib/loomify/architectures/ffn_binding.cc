// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ffn_binding.h"
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/configuration_internal.h"

namespace hrx::loomify_gguf::internal {
bool BindCanonicalFfnProjections(Producer &p,
                                 const model::LayerDescriptor &layer,
                                 uint64_t hidden, ConfigRows &rows,
                                 std::initializer_list<uint32_t> formats,
                                 const char *encoding_error) {
  const auto width = layer.feed_forward_width;
  const char *roles[] = {"ffn_gate", "ffn_up", "ffn_down"};
  CanonicalProjectionFacts operands[3];
  for (size_t i = 0; i < 3; ++i) {
    if (formats.size()) {
      const auto *tensor = Role(layer.tensors, roles[i]);
      if (!tensor || std::find(formats.begin(), formats.end(),
                               tensor->storage_type) == formats.end())
        return Fail(p.error, encoding_error);
    }
    if (!p.CanonicalProjection(layer.tensors, roles[i], i == 2 ? width : hidden,
                               i == 2 ? hidden : width, layer.index,
                               &operands[i]))
      return false;
  }
  AppendFfnRow(rows,
               {hidden, width, operands[0].storage_tag, operands[1].storage_tag,
                operands[2].storage_tag, operands[0].weight_bytes,
                operands[1].weight_bytes, operands[2].weight_bytes});
  return true;
}

bool BindFfnProjections(Producer &producer, const model::LayerDescriptor &layer,
                        uint64_t hidden,
                        std::initializer_list<uint32_t> down_formats,
                        std::vector<std::vector<uint64_t>> &rows) {
  const auto width = layer.feed_forward_width;
  if (!producer.Tensor(layer.tensors, "ffn_gate", hidden, width, {},
                       layer.index) ||
      !producer.Tensor(layer.tensors, "ffn_up", hidden, width, {},
                       layer.index) ||
      !producer.Tensor(layer.tensors, "ffn_down", width, hidden, down_formats,
                       layer.index))
    return false;
  const auto &gate = *Role(layer.tensors, "ffn_gate");
  const auto &up = *Role(layer.tensors, "ffn_up");
  const auto &down = *Role(layer.tensors, "ffn_down");
  CanonicalProjectionFacts gate_facts, up_facts;
  if (!CheckCanonicalProjection(gate, hidden, width, &gate_facts,
                                producer.error) ||
      !CheckCanonicalProjection(up, hidden, width, &up_facts, producer.error))
    return false;
  const FfnValues values{hidden,
                         width,
                         gate.storage_type,
                         up.storage_type,
                         down.storage_type,
                         gate.byte_size,
                         up.byte_size,
                         down.byte_size};
  return BuildFfnConfig(producer, values, rows);
}
} // namespace hrx::loomify_gguf::internal
