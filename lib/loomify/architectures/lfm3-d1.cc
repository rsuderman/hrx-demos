// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/ordinary_decoder.h"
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
  ConfigurationFacts facts;
  if (!out || !EmitDecisionBackbone(m, asset, s, &facts, error))
    return false;
  Producer p(s);
  p.error = error;
  uint64_t ids_bytes, ranges_bytes, ranges_origin, questions_origin,
      groups_origin, labels_origin, input_bytes;
  if (!Product(s.context_capacity, 4, &ids_bytes) ||
      !Product(s.context_capacity, 12, &ranges_bytes) ||
      !Sum(16, ids_bytes, &ranges_origin) ||
      !Sum(ranges_origin, ranges_bytes, &questions_origin) ||
      !Sum(questions_origin, 32 * 12, &groups_origin) ||
      !Sum(groups_origin, 256 * 8, &labels_origin) ||
      !Sum(labels_origin, 2048 * 8, &input_bytes))
    return Fail(error, "D1 packet extent overflow");
  p.Index("d1.model.token_capacity", s.context_capacity);
  p.Index("d1.model.question_capacity", 32);
  p.Index("d1.model.group_capacity", 256);
  p.Index("d1.model.label_capacity", 2048);
  p.Real("d1.model.temperature", float(m.decision->noul_temperature));
  p.Index("d1.packet.ids_origin", 16, "offset");
  p.Index("d1.packet.token_ranges_origin", ranges_origin, "offset");
  p.Index("d1.packet.question_ranges_origin", questions_origin, "offset");
  p.Index("d1.packet.group_ranges_origin", groups_origin, "offset");
  p.Index("d1.packet.label_records_origin", labels_origin, "offset");
  p.Index("d1.packet.input_bytes", input_bytes, "offset");
  p.Index("d1.packet.output_bytes", 256 * 4, "offset");
  facts.source += p.text.str();
  *out = std::move(facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal
