// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_ORDINARY_DECODER_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_ORDINARY_DECODER_H_
#include "lib/loomify/configuration_internal.h"
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/layer_values.h"
#include <initializer_list>
#include <string_view>

namespace hrx::loomify_gguf::internal {
bool ValidateTextOnlyVisionFacts(const model::ModelDescriptor &,
                                 bool interleaved, std::string *error);
bool EmitQwen2Ordinary(const model::ModelDescriptor &, const std::string &,
                       const ConfigurationSettings &, ConfigurationFacts *,
                       std::string *, std::string_view source_family);
bool EmitQwen3Ordinary(const model::ModelDescriptor &, const std::string &,
                       const ConfigurationSettings &, ConfigurationFacts *,
                       std::string *, std::string_view source_family);
// Owns canonical admission, binding, capacity accounting and attention row
// packing.
bool BindCanonicalAttentionMatrices(
    Producer &, const model::LayerDescriptor &, uint64_t hidden,
    const AttentionSizes &, ConfigRows &,
    std::initializer_list<uint32_t> formats = {},
    const char *encoding_error = "unsupported attention projection encoding");
bool BindOrdinaryAttentionMatrices(
    Producer &p, const model::LayerDescriptor &layer, uint64_t hidden,
    uint64_t query, uint64_t kv, ConfigRows &attention,
    std::initializer_list<uint32_t> formats = {2, 3, 6, 8, 12, 13, 14, 41});
bool BindOrdinaryDecoderMatrices(Producer &p,
                                 const model::LayerDescriptor &layer,
                                 uint64_t hidden, uint64_t query, uint64_t kv,
                                 ConfigRows &attention, ConfigRows &ffn);
bool EmitOrdinaryDecoderBaseFacts(Producer &p,
                                  const model::ModelDescriptor &model,
                                  const ConfigurationSettings &settings,
                                  std::string_view family_prefix,
                                  uint64_t query, uint64_t kv,
                                  const OrdinaryEmbeddingFacts &embedding,
                                  const ConfigRows &attention);
bool EmitOrdinaryDecoderFacts(Producer &p, const model::ModelDescriptor &model,
                              const ConfigurationSettings &settings,
                              std::string_view family_prefix, uint64_t query,
                              uint64_t kv,
                              const OrdinaryEmbeddingFacts &embedding,
                              const ConfigRows &attention,
                              const ConfigRows &ffn);
} // namespace hrx::loomify_gguf::internal
#endif
