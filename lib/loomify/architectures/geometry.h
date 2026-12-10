// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_GEOMETRY_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ARCHITECTURES_GEOMETRY_H_
#include <cstdint>
#include <string>
namespace hrx::loomify_gguf::internal {
inline bool Product(uint64_t a, uint64_t b, uint64_t *out) {
  if (b && a > uint64_t(INT64_MAX) / b)
    return false;
  *out = a * b;
  return true;
}
inline bool Sum(uint64_t a, uint64_t b, uint64_t *out) {
  if (a > uint64_t(INT64_MAX) || b > uint64_t(INT64_MAX) - a)
    return false;
  *out = a + b;
  return true;
}
// Pure checked formulas. Failure preserves *out and sets error when supplied.
struct AttentionSizes {
  uint64_t query_width;
  uint64_t key_width;
  uint64_t value_width;
  uint64_t output_input_width;
};

struct OrdinaryLayout {
  uint64_t history_capacity;
  uint64_t pool_capacity;
  uint64_t cache_base;
  uint64_t map_origin;
};

struct KvStorageSizes {
  uint64_t key_plane_bytes;
  uint64_t value_plane_bytes;
  uint64_t layer_bytes;
};

struct RecurrentSizes {
  uint64_t convolution_history_elements;
  uint64_t convolution_history_bytes;
  uint64_t recurrent_state_elements;
  uint64_t recurrent_state_bytes;
};

struct ShortConvSizes {
  uint64_t history_rows;
  uint64_t history_elements;
  uint64_t history_bytes;
};

bool ComputeAttentionSizes(uint64_t query_heads, uint64_t kv_heads,
                           uint64_t key_head_width, uint64_t value_head_width,
                           AttentionSizes *out, std::string *error);

bool ComputeOrdinaryLayout(uint64_t token_capacity, uint64_t context_capacity,
                           OrdinaryLayout *out, std::string *error);

bool ComputeKvStorageSizes(uint64_t key_width, uint64_t value_width,
                           uint64_t pool_capacity, uint64_t element_bytes,
                           KvStorageSizes *out, std::string *error);

bool ComputeRecurrentSizes(uint64_t convolution_kernel, uint64_t qkv_width,
                           uint64_t state_width, uint64_t value_width,
                           RecurrentSizes *out, std::string *error);

bool ComputeShortConvSizes(uint64_t kernel_width, uint64_t channels,
                           ShortConvSizes *out, std::string *error);
} // namespace hrx::loomify_gguf::internal
#endif
