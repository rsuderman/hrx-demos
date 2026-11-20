// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/lfm3_internal.h"
#include "lib/loomify/configuration_internal.h"
namespace hrx::loomify_gguf::internal {
bool EmitD1(const model::ModelDescriptor &m, const std::string &asset,
            const ConfigurationSettings &s, ConfigurationFacts *out,
            std::string *error) {
  if (m.family != "lfm3-d1" || !m.decision || m.decision->type != "lfm3-d1" ||
      m.embedding_width != 2048 || m.vocabulary_size != 128000 ||
      m.layers.size() != 24 || m.key_head_width != 128 ||
      m.value_head_width != 128 || !m.output_tied_to_embedding ||
      m.rope.base != 1e6)
    return Fail(error, "unsupported finite D1 task or backbone geometry");
  const auto &d = *m.decision;
  if (!PositiveF32(d.noul_temperature) || !PositiveF32(d.choice_temperature) ||
      !PositiveF32(d.score_temperature) ||
      float(d.noul_temperature) != float(d.choice_temperature) ||
      float(d.noul_temperature) != float(d.score_temperature))
    return Fail(error,
                "finite D1 requires equal positive F32 task temperatures");
  const auto *embedding = Role(m.globals, "token_embedding");
  const auto *output = Role(m.globals, "output");
  if (!embedding || !output || embedding->storage_type != 14 ||
      !SameTensor(*embedding, *output))
    return Fail(error, "finite D1 requires the tied Q6 embedding/output table");
  for (const auto &l : m.layers) {
    const bool attention = l.index >= 2 && l.index % 2 == 0;
    const uint64_t window = attention && l.index % 4 == 0 ? 256 : 0;
    if (l.feed_forward_width != 7680 || l.query_heads != 16 ||
        l.kind != (attention ? model::LayerKind::kAttention
                             : model::LayerKind::kShortConvolution) ||
        l.kv_heads != (attention ? 4u : 0u) || l.attention_window != window ||
        (attention && l.rope_base != (window ? 1e4 : 1e6)))
      return Fail(error, "unsupported finite D1 layer order or geometry");
  }
  return EmitLfm3Family(m, asset, s, Lfm3Execution::kD1Decision, out, error);
}
} // namespace hrx::loomify_gguf::internal
