// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_ROTARY_FREQUENCIES_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_ROTARY_FREQUENCIES_H_
#include <cstdint>
#include <string>
#include <vector>
namespace hrx::loomify_gguf {
// Exact ordinary NeoX recipe. Unsupported inputs retain device computation.
bool OrdinaryRotaryFrequencyBits(uint64_t width, float log_step,
                                 std::vector<uint32_t> *bits);
std::string EmitOrdinaryRotaryFrequencies(uint64_t width, float log_step,
                                          uint64_t stationary_pairs = 0);
} // namespace hrx::loomify_gguf
#endif
