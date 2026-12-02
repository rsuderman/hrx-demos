// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_ORDINARY_DECODER_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_ORDINARY_DECODER_H_
#include "lib/loomify/configuration_internal.h"
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/layer_values.h"
#include "tools/model/architecture_spec.h"
#include <initializer_list>
#include <string_view>

namespace hrx::loomify_gguf::internal {
bool ValidateTextOnlyVisionFacts(const model::ModelDescriptor &,
                                 bool interleaved, std::string *error);
bool EmitArchitecture(const model::ModelDescriptor &, const std::string &,
                      const ConfigurationSettings &, ConfigurationFacts *,
                      std::string *);
// Owns canonical admission, binding, capacity accounting and attention row
// packing.
bool BindCanonicalAttentionMatrices(
    Producer &, const model::LayerDescriptor &, uint64_t hidden,
    const AttentionSizes &, ConfigRows &,
    std::initializer_list<uint32_t> formats = {},
    const char *encoding_error = "unsupported attention projection encoding");
void EmitDecoderRootFacts(Producer &, const model::ModelDescriptor &,
                          const model::ArchitectureSpec &,
                          const OrdinaryEmbeddingFacts &);
void EmitDecoderModelFacts(Producer &, const model::ModelDescriptor &,
                           const model::ArchitectureSpec &, uint64_t, uint64_t,
                           const OrdinaryEmbeddingFacts &);
void EmitDecoderStateFacts(Producer &, const model::ModelDescriptor &,
                           const ConfigurationSettings &,
                           const OrdinaryLayout &, uint64_t, uint64_t, uint64_t,
                           uint64_t historybase = 256,
                           uint64_t historybytes = 4);
bool EmitPaddedDecoderFacts(Producer &, const model::ModelDescriptor &,
                            const ConfigurationSettings &,
                            const model::ArchitectureSpec &,
                            const OrdinaryLayout &,
                            const OrdinaryEmbeddingFacts &,
                            const CanonicalProjectionFacts &);
bool EmitGatedDeltaFacts(Producer &, const model::ModelDescriptor &,
                         const ConfigurationSettings &,
                         const model::ArchitectureSpec &,
                         const OrdinaryLayout &,
                         const OrdinaryEmbeddingFacts &);
// Shared numerical backbone after the separate D1 policy has admitted its task.
bool EmitDecisionBackbone(const model::ModelDescriptor &, const std::string &,
                          const ConfigurationSettings &, ConfigurationFacts *,
                          std::string *);
} // namespace hrx::loomify_gguf::internal
#endif
