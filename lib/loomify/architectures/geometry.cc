// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include <algorithm>
namespace hrx::loomify_gguf::internal {
namespace {
bool GeometryError(std::string *error, const char *message) {
  if (error)
    *error = message;
  return false;
}
bool PositiveIndex(uint64_t v) { return v && v <= uint64_t(INT64_MAX); }
} // namespace
bool ComputeAttentionSizes(uint64_t qh, uint64_t kh, uint64_t key,
                           uint64_t value, AttentionSizes *out,
                           std::string *error) {
  AttentionSizes v;
  if (!out || !PositiveIndex(qh) || !PositiveIndex(kh) || qh % kh ||
      !PositiveIndex(key) || !PositiveIndex(value) ||
      !Product(qh, key, &v.query_width) || !Product(kh, key, &v.key_width) ||
      !Product(kh, value, &v.value_width) ||
      !Product(qh, value, &v.output_input_width))
    return GeometryError(error, "invalid or overflowing attention dimensions");
  *out = v;
  return true;
}
bool ComputeOrdinaryLayout(uint64_t tokens, uint64_t context,
                           OrdinaryLayout *out, std::string *error) {
  OrdinaryLayout v;
  uint64_t rounded, history_bytes;
  v.history_capacity = std::max<uint64_t>(tokens, 129);
  v.map_origin = 2048;
  if (!out || !PositiveIndex(tokens) || !PositiveIndex(context) ||
      !Sum(context, 63, &rounded) ||
      !Product(rounded / 64, 64, &v.pool_capacity) ||
      !Product(4, v.history_capacity, &history_bytes) ||
      !Sum(768, history_bytes, &v.cache_base))
    return GeometryError(error, "invalid or overflowing ordinary layout");
  *out = v;
  return true;
}
bool ComputeKvStorageSizes(uint64_t key, uint64_t value, uint64_t pool,
                           uint64_t bytes, KvStorageSizes *out,
                           std::string *error) {
  KvStorageSizes v;
  if (!out || !PositiveIndex(key) || !PositiveIndex(value) ||
      !PositiveIndex(pool) || !PositiveIndex(bytes) ||
      !Product(key, pool, &v.key_plane_bytes) ||
      !Product(v.key_plane_bytes, bytes, &v.key_plane_bytes) ||
      !Product(value, pool, &v.value_plane_bytes) ||
      !Product(v.value_plane_bytes, bytes, &v.value_plane_bytes) ||
      !Sum(v.key_plane_bytes, v.value_plane_bytes, &v.layer_bytes))
    return GeometryError(error, "invalid or overflowing KV storage");
  *out = v;
  return true;
}
bool ComputeRecurrentSizes(uint64_t kernel, uint64_t qkv, uint64_t state,
                           uint64_t value, RecurrentSizes *out,
                           std::string *error) {
  RecurrentSizes v;
  if (!out || !PositiveIndex(kernel) || !PositiveIndex(qkv) ||
      !PositiveIndex(state) || !PositiveIndex(value) ||
      !Product(kernel - 1, qkv, &v.convolution_history_elements) ||
      !Product(4, v.convolution_history_elements,
               &v.convolution_history_bytes) ||
      !Product(state, value, &v.recurrent_state_elements) ||
      !Product(4, v.recurrent_state_elements, &v.recurrent_state_bytes))
    return GeometryError(error, "invalid or overflowing recurrent storage");
  *out = v;
  return true;
}
bool ComputeShortConvSizes(uint64_t kernel, uint64_t channels,
                           ShortConvSizes *out, std::string *error) {
  ShortConvSizes v;
  if (!out || !PositiveIndex(kernel) || !PositiveIndex(channels) ||
      !Product(kernel - 1, channels, &v.history_elements) ||
      !Product(4, v.history_elements, &v.history_bytes))
    return GeometryError(error, "invalid or overflowing convolution history");
  v.history_rows = kernel - 1;
  *out = v;
  return true;
}
} // namespace hrx::loomify_gguf::internal
