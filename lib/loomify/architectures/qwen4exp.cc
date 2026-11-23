// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/qwen4exp.h"
#include "lib/loomify/configuration_internal.h"
#include <set>

namespace hrx::loomify_gguf {
bool EmitQwen4ExpConfiguration(const model::ModelDescriptor &m,
                               const std::string &asset,
                               const ConfigurationSettings &settings,
                               ConfigurationFacts *out, std::string *error) {
  using namespace internal;
  if (!out || !error || asset.empty() || m.family != "qwen4exp" ||
      !m.qwen4exp || !m.ssm || !m.routed_experts || m.layers.empty())
    return Fail(error, "Qwen4Exp requires admitted source facts");
  const auto &f = *m.qwen4exp;
  if (!f.logical_vocabulary_size ||
      f.logical_vocabulary_size > m.vocabulary_size ||
      !settings.token_capacity || settings.token_capacity > 512 ||
      settings.context_capacity < settings.token_capacity ||
      settings.context_capacity > m.training_context ||
      m.layers.size() != m.stored_layer_count ||
      f.compression_ratios.size() != m.layers.size() || !f.residual_streams ||
      !f.hyperconnection_rank || !PositiveF32(m.rms_epsilon))
    return Fail(error, "invalid Qwen4Exp vocabulary/geometry/capacities");
  if (!settings.weight_members.empty()) {
    std::set<std::string> aliases;
    for (const auto &a : settings.weight_members)
      if (a.empty() || !aliases.insert(a).second)
        return Fail(error, "invalid split source aliases");
    if (settings.weight_members.front() != asset)
      return Fail(error, "split primary alias mismatch");
  }
  Producer p;
  p.asset = asset;
  p.error = error;
  std::set<std::string> names, roles;
  uint64_t members = 1;
  auto bind = [&](const std::vector<model::TensorBinding> &bindings,
                  std::optional<uint32_t> layer) {
    std::set<std::string> local;
    for (const auto &b : bindings) {
      const auto &t = b.tensor;
      if (b.role.empty() ||
          !std::all_of(b.role.begin(), b.role.end(),
                       [](char c) {
                         return (c >= 'a' && c <= 'z') ||
                                (c >= 'A' && c <= 'Z') ||
                                (c >= '0' && c <= '9') || c == '_';
                       }) ||
          !local.insert(b.role).second || !names.insert(t.name).second)
        return Fail(error, "invalid/duplicate parameter identity");
      uint64_t rows = 1, bytes = 0, end = 0;
      if (!t.rank || t.rank > 4 || t.normalized_extents[0] <= 0)
        return Fail(error, "invalid parameter rank");
      for (uint32_t i = 1; i < t.rank; ++i)
        if (t.normalized_extents[i] <= 0 ||
            !Product(rows, uint64_t(t.normalized_extents[i]), &rows))
          return Fail(error, "invalid parameter shape");
      if (!model::EncodedTensorByteSize(t.storage_type, t.normalized_extents[0],
                                        rows, &bytes) ||
          bytes != t.byte_size || !Sum(t.absolute_offset, bytes, &end))
        return Fail(error, "invalid parameter encoded extent");
      const auto count =
          settings.weight_members.empty() ? 1 : settings.weight_members.size();
      if (t.source_member >= count)
        return Fail(error, "missing explicit split member alias");
      members = std::max(members, uint64_t(t.source_member) + 1);
      const auto &source = settings.weight_members.empty()
                               ? asset
                               : settings.weight_members[t.source_member];
      p.facts.parameters.push_back({b.role, layer, source, t});
      if (layer)
        roles.insert(b.role);
    }
    return true;
  };
  if (!bind(m.globals, {}))
    return false;
  uint64_t expected = 6;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool sparse = f.compression_ratios[i] != 0;
    if (l.index != i || l.kind != (sparse ? model::LayerKind::kAttention
                                          : model::LayerKind::kGatedDeltaNet))
      return Fail(error, "invalid Qwen4Exp layer order");
    expected += 16 + (sparse ? 10 : 9);
    if (std::binary_search(f.ple_layers.begin(), f.ple_layers.end(), i))
      expected += 6;
    if (!bind(l.tensors, uint32_t(i)))
      return false;
  }
  if (p.facts.parameters.size() != expected ||
      (!settings.weight_members.empty() &&
       members != settings.weight_members.size()))
    return Fail(error, "incomplete parameter or split binding list");
  const auto prefix = std::string("qwen4exp.model.");
  for (const auto &[key, value] : std::vector<std::pair<std::string, uint64_t>>{
           {"hidden_size", m.embedding_width},
           {"physical_vocabulary_size", m.vocabulary_size},
           {"logical_vocabulary_size", f.logical_vocabulary_size},
           {"layer_count", m.layers.size()},
           {"residual_streams", f.residual_streams},
           {"hyperconnection_rank", f.hyperconnection_rank},
           {"query_heads", m.layers.front().query_heads},
           {"kv_heads", m.layers.front().kv_heads},
           {"head_size", m.key_head_width},
           {"rope_width", m.rope.width},
           {"token_capacity", settings.token_capacity},
           {"context_capacity", settings.context_capacity},
           {"expert_count", m.routed_experts->expert_count},
           {"experts_per_token", m.routed_experts->experts_per_token},
           {"expert_width", m.routed_experts->feed_forward_width},
           {"shared_width", m.routed_experts->shared_feed_forward_width},
           {"ssm_conv_kernel", m.ssm->convolution_kernel},
           {"ssm_state_width", m.ssm->state_width},
           {"ssm_inner_width", m.ssm->inner_width},
           {"ssm_key_heads", m.ssm->key_heads},
           {"ssm_value_heads", m.ssm->value_heads},
           {"indexer_heads", f.indexer_heads},
           {"indexer_key_width", f.indexer_key_width},
           {"indexer_top_k", f.indexer_top_k},
           {"ple_ngram", f.ple_ngram},
           {"ple_heads_per_ngram", f.ple_heads_per_ngram},
           {"ple_width", f.ple_width},
           {"ple_conv_kernel", f.ple_convolution},
           {"ple_reset_id", f.ple_reset_id},
           {"ple_image_id", f.ple_image_id},
           {"ple_table_rows", f.ple_table_rows},
           {"ple_logical_rows", f.ple_logical_rows}})
    p.Index(prefix + key, value);
  p.Real(prefix + "rms_epsilon", float(m.rms_epsilon));
  p.Real(prefix + "rope_log_step",
         float(-2 * std::log(m.rope.base) / m.rope.width));
  auto array = [&](const char *name, const std::vector<uint64_t> &values,
                   const char *type) {
    for (size_t i = 0; i < values.size(); ++i)
      p.Index(prefix + name + "_" + std::to_string(i), values[i], type);
  };
  array("ple_multiplier", f.ple_multipliers, "i64");
  array("ple_offset", f.ple_offsets, "i32");
  array("ple_prime", f.ple_vocabularies, "i64");
  array("ple_layer", f.ple_layers, "index");
  array("rope_section",
        std::vector<uint64_t>(m.rope.sections.begin(), m.rope.sections.end()),
        "index");
  std::vector<std::vector<uint64_t>> kinds;
  for (const auto &l : m.layers)
    kinds.push_back({l.kind == model::LayerKind::kAttention ? 1u : 0u,
                     l.attention_ordinal.value_or(0),
                     l.recurrent_ordinal.value_or(0),
                     f.compression_ratios[l.index]});
  p.Lookup("qwen4exp.config.layer_kind", kinds);
  for (const auto &role : roles) {
    std::vector<std::vector<uint64_t>> table;
    for (const auto &l : m.layers) {
      const auto *t = Role(l.tensors, role);
      table.push_back(t ? std::vector<uint64_t>{t->storage_type, t->byte_size}
                        : std::vector<uint64_t>{0, 0});
    }
    p.Lookup("qwen4exp.config." + role, table);
  }
  p.facts.source =
      p.text.str() + EmitWeightSourceConfiguration(settings.weight_members);
  *out = std::move(p.facts);
  error->clear();
  return true;
}
} // namespace hrx::loomify_gguf
