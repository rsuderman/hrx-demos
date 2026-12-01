// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_LAYER_VALUES_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_LAYER_VALUES_H_
#include <cstdint>
#include <vector>
namespace hrx::model {
struct LayerDescriptor;
}
namespace hrx::loomify_gguf::internal {
struct Producer;
using ConfigRows = std::vector<std::vector<uint64_t>>;
// Emitter-local values copied from checked source tensors. Widths are logical
// elements; byte lengths cover the complete encoded tensor. Tag zero is F32.
struct FfnValues {
  uint64_t hidden_width;
  uint64_t intermediate_width;
  uint32_t gate_tag;
  uint32_t up_tag;
  uint32_t down_tag;
  uint64_t gate_bytes;
  uint64_t up_bytes;
  uint64_t down_bytes;
};

struct FusedFfnValues {
  uint64_t hidden_width;
  uint64_t intermediate_width;
  uint32_t gate_up_tag;
  uint32_t down_tag;
  uint64_t gate_up_bytes;
  uint64_t down_bytes;
};

struct AttentionValues {
  uint64_t hidden_width;
  uint64_t query_width;
  uint64_t key_width;
  uint64_t value_width;
  uint64_t output_input_width;
  uint32_t query_tag;
  uint32_t key_tag;
  uint32_t value_tag;
  uint32_t output_tag;
  uint64_t query_bytes;
  uint64_t key_bytes;
  uint64_t value_bytes;
  uint64_t output_bytes;
};

struct FusedAttentionValues {
  uint64_t hidden_width;
  uint64_t query_width;
  uint64_t key_width;
  uint64_t value_width;
  uint64_t output_input_width;
  uint32_t qkv_tag;
  uint32_t output_tag;
  uint64_t qkv_bytes;
  uint64_t output_bytes;
};

struct LowRankAttentionValues {
  uint64_t hidden_width;
  uint64_t query_rank;
  uint64_t query_projection_width;
  uint64_t kv_rank;
  uint64_t kv_a_width;
  uint64_t kv_b_width;
  uint64_t output_input_width;
  uint32_t query_a_tag;
  uint32_t query_b_tag;
  uint32_t kv_a_tag;
  uint32_t kv_b_tag;
  uint32_t output_tag;
  uint64_t query_a_bytes;
  uint64_t query_b_bytes;
  uint64_t kv_a_bytes;
  uint64_t kv_b_bytes;
  uint64_t output_bytes;
};

struct ExpertValues {
  uint64_t hidden_width;
  uint64_t expert_width;
  uint64_t expert_count;
  uint32_t gate_tag;
  uint32_t up_tag;
  uint32_t down_tag;
  uint64_t gate_bytes;
  uint64_t up_bytes;
  uint64_t down_bytes;
};

struct FusedExpertValues {
  uint64_t hidden_width;
  uint64_t expert_width;
  uint64_t expert_count;
  uint32_t gate_up_tag;
  uint32_t down_tag;
  uint64_t gate_up_bytes;
  uint64_t down_bytes;
};

struct RouterValues {
  uint64_t hidden_width;
  uint64_t expert_count;
  uint64_t experts_per_token;
  uint32_t tag;
  uint64_t bytes;
};

struct GdnProjectionValues {
  uint64_t hidden_width;
  uint64_t qkv_width;
  uint64_t value_width;
  uint64_t value_heads;
  uint32_t qkv_tag;
  uint32_t gate_tag;
  uint32_t alpha_tag;
  uint32_t beta_tag;
  uint32_t output_tag;
  uint64_t qkv_bytes;
  uint64_t gate_bytes;
  uint64_t alpha_bytes;
  uint64_t beta_bytes;
  uint64_t output_bytes;
};

struct ShortConvValues {
  uint64_t hidden_width;
  uint64_t input_projection_width;
  uint64_t kernel_width;
  uint32_t input_tag;
  uint32_t output_tag;
  uint64_t input_bytes;
  uint64_t output_bytes;
};

void AppendFfnRow(ConfigRows &, const FfnValues &);
bool BuildFfnConfig(Producer &, const FfnValues &, ConfigRows &);
bool BuildFfnFormatsConfig(Producer &, const FfnValues &, ConfigRows &);
bool BuildAttentionConfig(Producer &, const AttentionValues &, ConfigRows &);
bool BuildFusedFfnConfig(Producer &, const FusedFfnValues &, ConfigRows &);
bool BuildFusedAttentionConfig(Producer &, const FusedAttentionValues &,
                               ConfigRows &);
bool BuildLowRankAttentionConfig(Producer &, const LowRankAttentionValues &,
                                 ConfigRows &);
bool BuildGdnProjectionConfig(Producer &, const GdnProjectionValues &,
                              ConfigRows &);
bool BuildShortConvConfig(Producer &, const ShortConvValues &, ConfigRows &);
void AppendExpertRow(ConfigRows &, const ExpertValues &);
void AppendRouterRow(ConfigRows &, const RouterValues &);
void AppendFusedExpertRow(ConfigRows &, const FusedExpertValues &);
bool BindQkvBiases(Producer &, const model::LayerDescriptor &, uint64_t query,
                   uint64_t key, uint64_t value);
bool BindQkNorms(Producer &, const model::LayerDescriptor &, uint64_t query,
                 uint64_t key);
} // namespace hrx::loomify_gguf::internal
#endif
