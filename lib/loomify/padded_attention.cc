// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/padded_attention.h"
#include <algorithm>
#include <cstring>
#include <limits>
namespace hrx::loomify_gguf {
namespace {
bool Fail(const char *message, std::string *error) {
  if (error)
    *error = message;
  return false;
}
bool Multiply(uint64_t a, uint64_t b, uint64_t *out) {
  if (b && a > std::numeric_limits<uint64_t>::max() / b)
    return false;
  *out = a * b;
  return true;
}
bool Add(uint64_t a, uint64_t b, uint64_t *out) {
  if (a > std::numeric_limits<uint64_t>::max() - b)
    return false;
  *out = a + b;
  return true;
}
} // namespace
bool DerivePaddedAttentionCache(const std::vector<PaddedAttentionLayer> &layers,
                                uint64_t physical_tokens, uint64_t cache_base,
                                uint64_t buffer_bytes, bool pooled,
                                PaddedAttentionCache *out, std::string *error) {
  if (!out || layers.empty() || layers.size() > 4096 || !physical_tokens ||
      physical_tokens > (pooled ? 4194304u : 262144u) ||
      (pooled && physical_tokens % 64) || cache_base % 4)
    return Fail("invalid padded attention pool/base/layer facts", error);
  uint64_t maximum = 0;
  for (const auto &l : layers) {
    if ((l.head_size != 256 && l.head_size != 512) || !l.query_heads ||
        l.query_heads > 128 || !l.kv_heads || l.kv_heads > l.query_heads ||
        l.query_heads % l.kv_heads)
      return Fail("invalid padded attention head grouping", error);
    maximum = std::max(maximum, l.kv_heads * l.head_size);
  }
  PaddedAttentionCache value;
  uint64_t bytes = 0;
  if (!Multiply(maximum, 2, &value.row_stride) ||
      !Multiply(physical_tokens, value.row_stride, &value.plane_stride) ||
      !Multiply(layers.size(), 2, &value.plane_count) ||
      !Multiply(value.plane_count, value.plane_stride, &bytes) ||
      !Add(cache_base, bytes, &value.arena_end) ||
      value.arena_end > buffer_bytes ||
      value.arena_end > uint64_t(std::numeric_limits<int64_t>::max()))
    return Fail("padded attention arena overflows or exceeds buffer", error);
  for (uint64_t i = 0; i < layers.size(); ++i) {
    uint64_t key = cache_base + 2 * i * value.plane_stride;
    value.planes.push_back({key, key + value.plane_stride});
  }
  *out = std::move(value);
  return true;
}
bool ValidatePaddedAttentionMap(uint64_t logical_tokens,
                                uint64_t physical_tokens,
                                const std::vector<int32_t> &pages,
                                std::string *error) {
  if (!logical_tokens || logical_tokens > 262144 || !physical_tokens ||
      physical_tokens > 4194304 || physical_tokens % 64)
    return Fail("invalid padded attention logical/physical page capacity",
                error);
  const uint64_t logical_pages = (logical_tokens + 63) / 64;
  const uint64_t physical_pages = physical_tokens / 64;
  if (logical_pages > physical_pages || pages.size() != logical_pages)
    return Fail("padded attention page map does not cover logical capacity",
                error);
  std::vector<bool> assigned(physical_pages, false);
  for (int32_t page : pages) {
    if (page < 0 || uint64_t(page) >= physical_pages || assigned[page])
      return Fail("invalid or duplicate padded attention physical page", error);
    assigned[page] = true;
  }
  return true;
}
bool ReadProportionalRotaryPairs(FILE *file, uint64_t file_size,
                                 const model::TensorRecord &t, uint64_t H,
                                 uint64_t *pairs, std::string *error) {
  if (!file || !pairs || (H != 256 && H != 512) || t.rank != 1 ||
      t.storage_type != 0 ||
      t.normalized_extents != std::array<int64_t, 4>{int64_t(H / 2), 1, 1, 1} ||
      t.byte_size != 2 * H || t.absolute_offset % 4 ||
      t.absolute_offset > file_size ||
      t.byte_size > file_size - t.absolute_offset ||
      t.absolute_offset > uint64_t(std::numeric_limits<int64_t>::max()))
    return Fail("invalid proportional rotary F32 tensor extent", error);
  std::vector<unsigned char> bytes(t.byte_size);
  if (fseeko(file, off_t(t.absolute_offset), SEEK_SET) ||
      std::fread(bytes.data(), 1, bytes.size(), file) != bytes.size())
    return Fail("cannot read proportional rotary tensor", error);
  const float tail = 1e30f;
  uint32_t tail_bits = 0;
  std::memcpy(&tail_bits, &tail, 4);
  uint64_t prefix = 0;
  bool suppressed = false;
  for (size_t i = 0; i < bytes.size(); i += 4) {
    uint32_t bits = uint32_t(bytes[i]) | uint32_t(bytes[i + 1]) << 8 |
                    uint32_t(bytes[i + 2]) << 16 | uint32_t(bytes[i + 3]) << 24;
    if (!suppressed && bits == 0x3f800000)
      ++prefix;
    else if (bits == tail_bits)
      suppressed = true;
    else
      return Fail("unsupported proportional rotary frequency payload", error);
  }
  if (!prefix)
    return Fail("empty proportional rotary active prefix", error);
  *pairs = prefix;
  return true;
}
} // namespace hrx::loomify_gguf
