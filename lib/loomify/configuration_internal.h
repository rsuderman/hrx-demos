// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_CONFIGURATION_INTERNAL_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_CONFIGURATION_INTERNAL_H_
#include "lib/loomify/configuration.h"
#include "lib/loomify/architectures/geometry.h"
#include "tools/model/tensor_names.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>
namespace hrx::loomify_gguf::internal {
inline bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}
inline const model::TensorRecord *
Role(const std::vector<model::TensorBinding> &items, const std::string &role) {
  const model::TensorRecord *found = nullptr;
  for (const auto &item : items)
    if (item.role == role) {
      if (found)
        return nullptr;
      found = &item.tensor;
    }
  return found;
}
inline bool SameTensor(const model::TensorRecord &a,
                       const model::TensorRecord &b) {
  return a.name == b.name && a.rank == b.rank &&
         a.normalized_extents == b.normalized_extents &&
         a.storage_type == b.storage_type &&
         a.absolute_offset == b.absolute_offset && a.byte_size == b.byte_size &&
         a.source_member == b.source_member &&
         a.source_asset == b.source_asset &&
         a.source_header_sha256 == b.source_header_sha256;
}
// Keep source checkpoint ranges separate from native origins. Restrict both
// metadata and derived geometry to the native signed index/offset domain.
inline bool PositiveF32(double value) {
  return std::isfinite(value) && std::isfinite(float(value)) &&
         float(value) > 0;
}
struct CanonicalProjectionFacts {
  uint32_t storage_tag;
  uint64_t weight_bytes, input_width, output_width;
};
struct OrdinaryEmbeddingFacts {
  uint32_t storage_tag;
  uint64_t weight_bytes, hidden_size, vocabulary_size;
};
inline bool CheckEncodedExtent(const model::TensorRecord &tensor,
                               uint64_t input, uint64_t output,
                               std::string *error) {
  uint64_t bytes;
  if (!model::EncodedTensorByteSize(tensor.storage_type, input, output,
                                    &bytes) ||
      bytes > uint64_t(INT64_MAX))
    return Fail(error, "invalid encoded tensor extent: " + tensor.name);
  if (bytes != tensor.byte_size)
    return Fail(error, "invalid encoded tensor byte range: " + tensor.name);
  return true;
}
inline constexpr uint64_t kWideKQuantProjectionWidth = 36864;

inline bool CheckCanonicalProjection(const model::TensorRecord &tensor,
                                     uint64_t input, uint64_t output,
                                     CanonicalProjectionFacts *facts,
                                     std::string *error) {
  uint64_t block = 0, maximum = 0;
  switch (tensor.storage_type) {
  case 0:
  case 1:
  case 30:
    block = 1;
    maximum = 32768;
    break;
  case 11:
  case 13:
  case 21:
  case 22:
  case 23:
    block = 256;
    maximum = 32768;
    break;
  case 12:
  case 14:
    block = 256;
    maximum = kWideKQuantProjectionWidth;
    break;
  case 2:
  case 3:
  case 20:
  case 41:
    block = 128;
    maximum = 32768;
    break;
  case 6:
  case 7:
  case 8:
    block = 32;
    maximum = 32768;
    break;
  default:
    return Fail(error,
                "unsupported canonical projection encoding: " + tensor.name);
  }
  const uint64_t output_limit =
      tensor.storage_type == 1 || tensor.storage_type == 30 ||
              tensor.storage_type == 8 || tensor.storage_type == 14
          ? 262208
          : 262144;
  if (!facts || (tensor.storage_type == 0 && output > 32768) || input < block ||
      ((tensor.storage_type == 6 || tensor.storage_type == 7 ||
        tensor.storage_type == 8) &&
       input < 128) ||
      input > maximum || input % block || !output || output > output_limit)
    return Fail(error,
                "unsupported canonical projection geometry: " + tensor.name);
  if (!CheckEncodedExtent(tensor, input, output, error))
    return false;
  *facts = {tensor.storage_type, tensor.byte_size, input, output};
  return true;
}
inline bool CheckOrdinaryEmbedding(const model::TensorRecord &tensor,
                                   uint64_t hidden, uint64_t vocabulary,
                                   OrdinaryEmbeddingFacts *facts,
                                   std::string *error) {
  const uint64_t block =
      (tensor.storage_type == 1 || tensor.storage_type == 30) ? 1
      : (tensor.storage_type == 6 || tensor.storage_type == 7 ||
         tensor.storage_type == 8)
          ? 32
      : tensor.storage_type == 41 ? 128
                                  : 256;
  const uint64_t vocabulary_limit = tensor.storage_type == 8 ||
                                            tensor.storage_type == 14 ||
                                            tensor.storage_type == 30
                                        ? 262208
                                        : 262144;
  if (!facts ||
      (tensor.storage_type != 1 && tensor.storage_type != 6 &&
       tensor.storage_type != 7 && tensor.storage_type != 8 &&
       tensor.storage_type != 12 && tensor.storage_type != 13 &&
       tensor.storage_type != 14 && tensor.storage_type != 30 &&
       tensor.storage_type != 41) ||
      (tensor.storage_type == 30 && hidden % 32) ||
      hidden < (tensor.storage_type == 1 || tensor.storage_type == 30
                    ? 32
                    : block) ||
      hidden > 32768 || hidden % block || !vocabulary ||
      vocabulary > vocabulary_limit)
    return Fail(error, "unsupported ordinary embedding geometry or encoding: " +
                           tensor.name);
  if (!CheckEncodedExtent(tensor, hidden, vocabulary, error))
    return false;
  *facts = {tensor.storage_type, tensor.byte_size, hidden, vocabulary};
  return true;
}
struct LayerRotaryFacts {
  uint64_t window, width;
  float log_step;
};
struct Producer {
  Producer() = default;
  explicit Producer(const ConfigurationSettings &s)
      : runtime_pool_keys(s.runtime_pool_keys),
        resolved_model_(s.resolved_model_) {}
  std::vector<std::string> runtime_pool_keys;

private:
  const model::ModelDescriptor *resolved_model_ = nullptr;

public:
  ConfigurationFacts facts;
  std::map<std::string, model::TensorRecord> identities;
  std::ostringstream text;
  const model::ModelDescriptor *model = nullptr;
  std::string asset;
  std::string *error;
  std::map<uint32_t, uint64_t> projection_widths;
  uint64_t packed_input_width = 0;
  void Projection(const model::TensorRecord &tensor, uint64_t input,
                  uint64_t output) {
    Projection(tensor.storage_type, input, output);
  }
  void Projection(uint32_t tag, uint64_t input, uint64_t output) {
    projection_widths[tag] = std::max(projection_widths[tag], output);
    packed_input_width = std::max(packed_input_width, input);
  }
  void ProjectionCapacities() {
    for (const auto &entry : std::vector<std::pair<uint32_t, const char *>>{
             {2, "ggml.linear_q4_0_q8_1_x4."},
             {3, "ggml.linear_q4_1_q8_1_x4."},
             {6, "ggml.linear_q5_0_q8_1_x4."},
             {7, "ggml.linear_q5_1_q8_1_x4."},
             {12, "ggml.linear_q4k_q8_1_x4."},
             {13, "ggml.linear_q5k_q8_1_x4."},
             {14, "ggml.linear_q6k_q8_1_x4."},
             {8, "ggml.linear_q8_0_q8_1_x4."},
             {23, "ggml.linear_iq4_xs_q8_1_x4."},
             {20, "ggml.linear_iq4_nl_q8_1_x4."},
             {41, "ggml.linear_q1_0_q8_1_x4."},
             {21, "ggml.linear_iq3_s_q8_1_x4."},
             {22, "ggml.linear_iq2_s_q8_1_x4."},
             {11, "ggml.linear_q3k_q8_1_x4."}}) {
      // The operation owns format support. This only sizes the reused product
      // from its actual tensor consumers; unused products receive a minimal
      // bound.
      Index(std::string(entry.second) + "token_capacity", 512);
      Index(std::string(entry.second) + "output_capacity",
            std::max<uint64_t>(1, projection_widths[entry.first]));
    }
    Index("ggml.quantize_q8_1_x4.group_capacity",
          std::max<uint64_t>(1, 512 * ((packed_input_width + 127) / 128)));
  }
  void Index(const std::string &name, uint64_t value,
             const char *type = "index") {
    if (name.size() >= 14 &&
        name.compare(name.size() - 14, 14, ".pool_capacity") == 0 &&
        name != "loomify.serving.pool_capacity")
      facts.attention_pool_keys.push_back(name);
    if (std::find(runtime_pool_keys.begin(), runtime_pool_keys.end(), name) !=
        runtime_pool_keys.end()) {
      facts.runtime_pool_defaults.emplace_back(name, std::to_string(value));
      // Serving preparation checks this domain before binding the late pool.
      // Keep those checked facts available during numerical template selection.
      if (name == "loomify.attention.pool_capacity")
        text << "config.decl @" << name
             << " : %pool: index where [range(%pool, 0, 4194304), "
                "multiple_of(%pool, 64)]\n";
      return;
    }
    text << "config.def @" << name << " = " << value << " : " << type << '\n';
  }
  void OrdinaryPreparation(uint64_t hidden, uint64_t layers, uint64_t kv,
                           uint64_t history, uint64_t tokens, uint64_t context,
                           uint64_t pool, uint64_t cache_base,
                           uint64_t map_origin, uint64_t recurrent_origin = 256,
                           uint64_t recurrent_bytes = 4) {
    // The serving pool guard admits at most 2^22 tokens. Prove all repeated
    // plane strides and arena additions fit signed native offsets at that
    // bound.
    uint64_t planes, stride, arena, end;
    facts.pool_geometry_valid =
        Product(layers, 2, &planes) && Product(4194304, kv, &stride) &&
        Product(stride, 2, &stride) && Product(planes, stride, &arena) &&
        Sum(cache_base, arena, &end);
    facts.specialized_decode = tokens > 1;
    Index("loomify.serving.hidden_size", hidden);
    Index("loomify.serving.layer_count", layers);
    Index("loomify.serving.kv_size", kv);
    Index("loomify.serving.history_capacity", history);
    Index("loomify.serving.token_capacity", tokens);
    Index("loomify.serving.cache_capacity", context);
    Index("loomify.serving.pool_capacity", pool);
    Index("loomify.serving.cache_base", cache_base, "offset");
    Index("loomify.serving.map_origin", map_origin, "offset");
    Index("loomify.serving.recurrent_origin", recurrent_origin, "offset");
    Index("loomify.serving.recurrent_bytes", recurrent_bytes);
  }
  void Real(const std::string &name, float value) {
    text << "config.def @" << name << " = " << std::scientific
         << std::setprecision(std::numeric_limits<float>::max_digits10) << value
         << " : f32\n";
  }
  bool TensorShape(const std::vector<model::TensorBinding> &bindings,
                   const std::string &role,
                   std::initializer_list<uint64_t> dimensions,
                   std::initializer_list<uint32_t> tags,
                   std::optional<uint32_t> layer = std::nullopt) {
    std::string expected_name;
    const bool resolved = model && model == resolved_model_;
    if (!resolved && (!model || !model::ExpectedTensorName(*model, role, layer,
                                                           &expected_name)))
      return Fail(error, "unsupported tensor role/scope: " + role);
    if (resolved && (layer ? *layer >= model->layers.size() ||
                                 model->layers[*layer].index != *layer ||
                                 &bindings != &model->layers[*layer].tensors
                           : &bindings != &model->globals))
      return Fail(error, "unsupported tensor role/scope: " + role);
    const auto *t = Role(bindings, role);
    if (!t)
      return Fail(error, "requires exactly one tensor role: " + role);
    const auto &key = resolved ? t->name : expected_name;
    if (dimensions.size() == 0 || dimensions.size() > 3)
      return Fail(error, "unsupported tensor rank: " + key);
    std::array<int64_t, 4> expected{1, 1, 1, 1};
    size_t dimension = 0;
    for (uint64_t extent : dimensions) {
      if (!extent || extent > uint64_t(INT64_MAX))
        return Fail(error, "overflowing tensor geometry: " + key);
      expected[dimension++] = int64_t(extent);
    }
    if (t->name != key || t->rank != dimensions.size() ||
        t->normalized_extents != expected ||
        (tags.size() &&
         std::find(tags.begin(), tags.end(), t->storage_type) == tags.end()))
      return Fail(error, "unsupported tensor name, shape or encoding: " + key);
    return Parameter(*t, role, layer);
  }
  bool Parameter(const model::TensorRecord &t, const std::string &role,
                 std::optional<uint32_t> layer,
                 const std::string &source = {}) {
    if (!t.rank || t.rank > 4 || t.normalized_extents[0] <= 0)
      return Fail(error, "invalid parameter rank: " + t.name);
    uint64_t rows = 1, bytes = 0, end = 0;
    for (uint32_t i = 1; i < t.rank; ++i)
      if (t.normalized_extents[i] <= 0 ||
          !Product(rows, uint64_t(t.normalized_extents[i]), &rows))
        return Fail(error, "invalid parameter shape: " + t.name);
    if (!model::EncodedTensorByteSize(t.storage_type, t.normalized_extents[0],
                                      rows, &bytes) ||
        bytes > uint64_t(INT64_MAX) || bytes != t.byte_size ||
        !Sum(t.absolute_offset, bytes, &end))
      return Fail(error, "invalid encoded tensor byte range: " + t.name);
    auto [existing, inserted] = identities.emplace(t.name, t);
    if (!inserted && !SameTensor(existing->second, t))
      return Fail(error, "inconsistent aliases for tensor: " + t.name);
    facts.parameters.push_back(
        {role, layer,
         source.empty() ? (t.source_asset.empty() ? asset : t.source_asset)
                        : source,
         t});
    return true;
  }
  bool Finish(ConfigurationFacts *out, std::string *error) {
    facts.source = text.str();
    *out = std::move(facts);
    if (error)
      error->clear();
    return true;
  }
  bool Tensor(const std::vector<model::TensorBinding> &bindings,
              const std::string &role, uint64_t in, uint64_t out,
              std::initializer_list<uint32_t> tags,
              std::optional<uint32_t> layer = std::nullopt,
              uint32_t expected_rank = 0) {
    const auto rank = expected_rank ? expected_rank : (out == 1 ? 1u : 2u);
    if (rank == 1 && out == 1)
      return TensorShape(bindings, role, {in}, tags, layer);
    if (rank == 2)
      return TensorShape(bindings, role, {in, out}, tags, layer);
    return Fail(error, "unsupported rank for tensor role: " + role);
  }
  bool CanonicalProjection(const std::vector<model::TensorBinding> &bindings,
                           const std::string &role, uint64_t input,
                           uint64_t output, std::optional<uint32_t> layer,
                           CanonicalProjectionFacts *result) {
    const auto *tensor = Role(bindings, role);
    CanonicalProjectionFacts checked;
    if (!result || !tensor)
      return Fail(error, "requires exactly one projection role: " + role);
    if (!CheckCanonicalProjection(*tensor, input, output, &checked, error) ||
        !Tensor(bindings, role, input, output, {}, layer, 2))
      return false;
    Projection(*tensor, input, output);
    *result = checked;
    return true;
  }
  bool OrdinaryEmbedding(const std::vector<model::TensorBinding> &bindings,
                         const std::string &role, uint64_t hidden,
                         uint64_t vocabulary, OrdinaryEmbeddingFacts *result) {
    const auto *tensor = Role(bindings, role);
    OrdinaryEmbeddingFacts checked;
    if (!result || !tensor)
      return Fail(error, "requires exactly one embedding role: " + role);
    if (!CheckOrdinaryEmbedding(*tensor, hidden, vocabulary, &checked, error) ||
        !Tensor(bindings, role, hidden, vocabulary, {}, std::nullopt, 2))
      return false;
    *result = checked;
    return true;
  }
  // The family admits nonempty layer facts; this writes only typed constants.
  void LayerRotaryLookup(const std::vector<LayerRotaryFacts> &rows) {
    text
        << "func.def public pure inline @loomify.config.layer_rotary(%layer: index) -> (index, index, f32) where [range(%layer, 0, "
        << rows.size() - 1 << ")] {\n";
    const auto emit = [&](const std::string &prefix,
                          const LayerRotaryFacts &row, const char *indent) {
      text << indent << "%" << prefix << "w = index.constant " << row.window
           << " : index\n"
           << indent << "%" << prefix << "r = index.constant " << row.width
           << " : index\n"
           << indent << "%" << prefix << "s = scalar.constant "
           << std::scientific
           << std::setprecision(std::numeric_limits<float>::max_digits10)
           << row.log_step << " : f32\n";
    };
    emit("v0_", rows.back(), "  ");
    for (size_t i = 0; i + 1 < rows.size(); ++i) {
      const auto prior = "v" + std::to_string(i) + "_";
      const auto next = "v" + std::to_string(i + 1) + "_";
      const auto current = "c" + std::to_string(i) + "_";
      text << "  %l" << i << " = index.constant " << i << " : index\n"
           << "  %is" << i << " = index.cmp eq, %layer, %l" << i
           << " : index\n  %" << next << "w, %" << next << "r, %" << next
           << "s = scf.if %is" << i << " -> (index, index, f32) {\n";
      emit(current, rows[i], "    ");
      text << "    scf.yield %" << current << "w, %" << current << "r, %"
           << current << "s : index, index, f32\n  } else {\n"
           << "    scf.yield %" << prior << "w, %" << prior << "r, %" << prior
           << "s : index, index, f32\n  }\n";
    }
    const auto last = "v" + std::to_string(rows.size() - 1) + "_";
    text << "  func.return %" << last << "w, %" << last << "r, %" << last
         << "s : index, index, f32\n}\n";
  }
  // Scalar cases contain facts only. The layer range is a caller precondition;
  // the final arm represents the last valid layer rather than a new fallback.
  void Lookup(const std::string &name,
              const std::vector<std::vector<uint64_t>> &rows) {
    const auto width = rows.front().size();
    std::string types;
    for (size_t j = 0; j < width; ++j)
      types += (j ? ", index" : "index");
    text << "func.def public pure inline @" << name << "(%layer: index) -> ("
         << types << ") where [range(%layer, 0, " << rows.size() - 1
         << ")] {\n";
    for (size_t j = 0; j < width; ++j)
      text << "  %v0_" << j << " = index.constant " << rows.back()[j]
           << " : index\n";
    size_t version = 0;
    for (size_t i = 0; i + 1 < rows.size(); ++i) {
      text << "  %l" << i << " = index.constant " << i << " : index\n"
           << "  %is" << i << " = index.cmp eq, %layer, %l" << i
           << " : index\n  ";
      for (size_t j = 0; j < width; ++j)
        text << (j ? ", " : "") << "%v" << version + 1 << "_" << j;
      text << " = scf.if %is" << i << " -> (" << types << ") {\n";
      for (size_t j = 0; j < width; ++j)
        text << "    %c" << i << "_" << j << " = index.constant " << rows[i][j]
             << " : index\n";
      text << "    scf.yield ";
      for (size_t j = 0; j < width; ++j)
        text << (j ? ", " : "") << "%c" << i << "_" << j;
      text << " : " << types << "\n  } else {\n    scf.yield ";
      for (size_t j = 0; j < width; ++j)
        text << (j ? ", " : "") << "%v" << version << "_" << j;
      text << " : " << types << "\n  }\n";
      ++version;
    }
    text << "  func.return ";
    for (size_t j = 0; j < width; ++j)
      text << (j ? ", " : "") << "%v" << version << "_" << j;
    text << " : " << types << "\n}\n";
  }
};
} // namespace hrx::loomify_gguf::internal
#endif
