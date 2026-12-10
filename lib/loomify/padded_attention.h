// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_PADDED_ATTENTION_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_PADDED_ATTENTION_H_
#include "tools/model/gguf_catalog.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
namespace hrx::loomify_gguf {
struct PaddedAttentionLayer {
  uint64_t head_size = 0, query_heads = 0, kv_heads = 0;
};
struct PaddedAttentionCache {
  uint64_t row_stride = 0, plane_stride = 0, plane_count = 0, arena_end = 0;
  std::vector<std::array<uint64_t, 2>> planes;
};
// Checked padded F16 planes. The pool is physical tokens, never logical
// context. Native pooled preparation uses multiples64; dense direct fixtures
// may opt out. Failure leaves the caller's result unchanged.
bool DerivePaddedAttentionCache(const std::vector<PaddedAttentionLayer> &layers,
                                uint64_t physical_tokens, uint64_t cache_base,
                                uint64_t buffer_bytes, bool pooled,
                                PaddedAttentionCache *out, std::string *error);
// Owning host admission for the initial no-eviction pooled profile. Every
// logical page has a distinct in-range physical page before numerical launch.
bool ValidatePaddedAttentionMap(uint64_t logical_tokens,
                                uint64_t physical_tokens,
                                const std::vector<int32_t> &pages,
                                std::string *error);
// Read the maintained proportional-frequency representation from its actual
// F32[H/2] payload. Admits one nonempty prefix of1 followed by F32(1e30),
// including the full prefix. No arbitrary-frequency approximation is implied.
// File is borrowed; catalog size/ranges must come from the native GGUF reader.
bool ReadProportionalRotaryPairs(FILE *file, uint64_t file_size,
                                 const model::TensorRecord &tensor,
                                 uint64_t head_size, uint64_t *pairs,
                                 std::string *error);
} // namespace hrx::loomify_gguf
#endif
