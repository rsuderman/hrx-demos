// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOMIFY_TOOLS_MODEL_QWEN35MOE_CAPABILITIES_H_
#define LOOMIFY_TOOLS_MODEL_QWEN35MOE_CAPABILITIES_H_
#include "tools/model/model_descriptor.h"
#include <algorithm>

namespace hrx::model {
// Intersection of the existing 256/top8 router, indexed projections and
// Qwen hybrid layout. These are operation bounds, not checkpoint identities.
inline bool CheckRoutedGdnCapabilities(const ModelDescriptor &m, bool grouped,
                                       std::string *error) {
  auto fail = [&](const std::string &why) {
    if (error)
      *error = m.family + " capability: " + why;
    return false;
  };
  const auto E = m.embedding_width;
  if (E < 2048 || E > 3072 || E % 256)
    return fail("hidden width must be 2048..3072, multiple of 256");
  const uint64_t experts = grouped ? 512 : 256;
  if (!m.routed_experts || m.routed_experts->expert_count != experts ||
      m.routed_experts->experts_per_token != (grouped ? 10u : 8u))
    return fail(grouped ? "routing requires 512 experts and top10"
                        : "routing requires 256 experts and top8");
  const auto F = m.routed_experts->feed_forward_width;
  if (!((F >= 512 && F <= 1024 && F % 256 == 0) || F == 1536))
    return fail(
        "expert/shared width must be 512..1024, multiple of 256, or 1536");
  if (m.routed_experts->shared_feed_forward_width != F)
    return fail("shared width must equal expert width");
  if (m.layers.empty() || m.layers.size() > 64 || !m.ssm)
    return fail("requires 1..64 hybrid layers and recurrent facts");
  const auto &ssm = *m.ssm;
  if (m.key_head_width != 256 || m.value_head_width != 256 ||
      ssm.state_width != 128 || ssm.key_heads != 16 || !ssm.value_heads ||
      ssm.value_heads > 64 || ssm.value_heads % 16 ||
      ssm.inner_width != 128 * ssm.value_heads || ssm.convolution_kernel != 4)
    return fail("unsupported attention/recurrent head layout");
  if (!m.vocabulary_size || m.vocabulary_size > 262144)
    return fail("vocabulary size must be 1..262144");
  uint64_t attention = 0, recurrent = 0;
  const auto Q = m.layers.front().query_heads, K = m.layers.front().kv_heads;
  if (!Q || Q > 32 || !K || K > 4 || Q % K)
    return fail(
        "attention requires query heads 1..32 divisible by KV heads 1..4");
  if (grouped && (E != 2048 || F != 512 || Q != 16 || K != 2 ||
                  ssm.value_heads != 32 || m.rope.width != 64))
    return fail("unsupported grouped GDN geometry");
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &layer = m.layers[i];
    if (layer.index != i || layer.feed_forward_width != F ||
        layer.query_heads != Q || layer.kv_heads != K)
      return fail("nonuniform layer geometry or identity");
    if (layer.kind == LayerKind::kGatedDeltaNet) {
      if (!layer.recurrent_ordinal || *layer.recurrent_ordinal != recurrent++ ||
          layer.attention_ordinal)
        return fail("invalid recurrent ordinal");
    } else if (layer.kind == LayerKind::kAttention) {
      if (!layer.attention_ordinal || *layer.attention_ordinal != attention++ ||
          layer.recurrent_ordinal)
        return fail("invalid attention ordinal");
    } else
      return fail("unsupported layer kind");
    for (const char *role : {"expert_gate", "expert_up", "expert_down",
                             "shared_gate", "shared_up", "shared_down"}) {
      const auto it =
          std::find_if(layer.tensors.begin(), layer.tensors.end(),
                       [&](const auto &t) { return t.role == role; });
      const std::string label = "layer " + std::to_string(i) + " " + role;
      if (it == layer.tensors.end())
        return fail(label + " missing");
      const auto &t = it->tensor;
      const bool expert = std::string(role).find("expert_") == 0;
      const bool down = std::string(role).find("down") != std::string::npos;
      const bool gate = std::string(role) == "expert_gate";
      const auto tag = t.storage_type;
      const bool valid_tag = grouped ? (tag == 12 || tag == 14)
                             : expert
                                 ? (tag == 12 || tag == 14 ||
                                    (!gate && tag == 8) || (down && tag == 13))
                                 : (tag == 12 || tag == 14 || tag == 8);
      if (!valid_tag)
        return fail(label + " unsupported encoding " + std::to_string(tag));
      if (expert && down) {
        const bool supported =
            tag == 8 ? ((F <= 1024) || (F == 1536 && E <= 2304))
                     : (F % 256 == 0 && ((F <= 1024 && E % 1024 == 0) ||
                                         (F == 1536 && E == 2048)));
        if (!supported)
          return fail(label + " encoding " + std::to_string(tag) +
                      " cannot execute hidden/expert widths " +
                      std::to_string(E) + "/" + std::to_string(F));
      }
      const uint64_t input = down ? F : E, output = down ? E : F;
      if (t.rank != (expert ? 3u : 2u) ||
          t.normalized_extents !=
              std::array<int64_t, 4>{int64_t(input), int64_t(output),
                                     expert ? int64_t(experts) : 1, 1})
        return fail(label + " tensor shape disagrees with configured widths");
      uint64_t bytes;
      if (!EncodedTensorByteSize(tag, input, output * (expert ? experts : 1),
                                 &bytes) ||
          bytes != t.byte_size)
        return fail(label +
                    " incomplete encoded rows or incorrect byte extent");
    }
  }
  if (!attention || attention > 16 || !recurrent || recurrent > 48)
    return fail("requires 1..16 attention and 1..48 recurrent layers");
  return true;
}
} // namespace hrx::model
#endif
