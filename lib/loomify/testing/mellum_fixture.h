// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_MELLUM_FIXTURE_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_MELLUM_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <array>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
namespace hrx::loomify_gguf::testing::mellum {
inline model::GgufCatalog Catalog(uint32_t layers = 6,
                                  uint32_t query_heads = 32,
                                  uint32_t kv_heads = 4, uint32_t window = 1024,
                                  bool alternate_formats = false) {
  model::GgufCatalog c;
  c.architecture = "mellum";
  c.name = "Mellum header fixture";
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", layers},
           {"context_length", 131072},
           {"embedding_length", 2304},
           {"feed_forward_length", 7168},
           {"attention.head_count", query_heads},
           {"attention.head_count_kv", kv_heads},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"expert_count", 64},
           {"expert_used_count", 8},
           {"expert_feed_forward_length", 896},
           {"attention.sliding_window", window},
           {"rope.scaling.original_context_length", 8192}})
    c.metadata.push_back({std::string("mellum.") + key, 4, value});
  for (auto [key, value] : std::vector<std::pair<const char *, double>>{
           {"rope.freq_base", 500000},
           {"rope.freq_base_swa", 500000},
           {"rope.scaling.factor", 16},
           {"rope.scaling.yarn_attn_factor", 1.2772588729858398},
           {"rope.scaling.yarn_beta_fast", 32},
           {"rope.scaling.yarn_beta_slow", 1},
           {"attention.layer_norm_rms_epsilon", double(float(1e-6))}})
    c.metadata.push_back({std::string("mellum.") + key, 6, value});
  c.metadata.push_back({"mellum.rope.scaling.type", 8, std::string("yarn")});
  model::MetadataRecord pattern;
  pattern.key = "mellum.attention.sliding_window_pattern";
  pattern.source_type = 9;
  pattern.element_type = 7;
  pattern.element_count = layers;
  for (uint32_t i = 0; i < layers; ++i)
    pattern.elements.push_back(bool(i % 4 != 3));
  c.metadata.push_back(pattern);
  model::MetadataRecord vocab;
  vocab.key = "tokenizer.ggml.tokens";
  vocab.source_type = 9;
  vocab.element_type = 8;
  vocab.element_count = 98304;
  vocab.elements_omitted = true;
  c.metadata.push_back(vocab);
  uint64_t next = 4096;
  const auto tensor = [&](std::string name, uint32_t tag, uint64_t a,
                          uint64_t b = 1, uint64_t x = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.storage_type = tag;
    t.rank = x != 1 ? 3 : b != 1 ? 2 : 1;
    t.normalized_extents = {int64_t(a), int64_t(b), int64_t(x), 1};
    // Independent on-disk block facts; do not call the producer's byte-size
    // helper.
    uint64_t block = 1, bytes = 4;
    switch (tag) {
    case 0:
      break;
    case 6:
      block = 32;
      bytes = 22;
      break;
    case 8:
      block = 32;
      bytes = 34;
      break;
    case 12:
      block = 256;
      bytes = 144;
      break;
    case 13:
      block = 256;
      bytes = 176;
      break;
    case 14:
      block = 256;
      bytes = 210;
      break;
    default:
      std::abort();
    }
    if (a % block)
      std::abort();
    t.byte_size = a / block * bytes * b * x;
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", alternate_formats ? 12 : 8, 2304, 98304);
  tensor("output.weight", 8, 2304, 98304);
  tensor("output_norm.weight", 0, 2304);
  constexpr std::array<std::array<uint32_t, 3>, 6> tags{{{12, 12, 6},
                                                         {12, 12, 8},
                                                         {12, 13, 6},
                                                         {12, 14, 6},
                                                         {12, 14, 8},
                                                         {14, 8, 8}}};
  for (uint32_t i = 0; i < layers; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    const auto tuple = tags[i % tags.size()];
    tensor(p + "attn_norm.weight", 0, 2304);
    tensor(p + "ffn_norm.weight", 0, 2304);
    tensor(p + "attn_q_norm.weight", 0, 128);
    tensor(p + "attn_k_norm.weight", 0, 128);
    tensor(p + "attn_q.weight", alternate_formats ? 12 : 8, 2304,
           query_heads * 128);
    tensor(p + "attn_k.weight", 8, 2304, kv_heads * 128);
    tensor(p + "attn_v.weight", 8, 2304, kv_heads * 128);
    tensor(p + "attn_output.weight", 8, query_heads * 128, 2304);
    tensor(p + "ffn_gate_inp.weight", 0, 2304, 64);
    tensor(p + "ffn_gate_exps.weight", tuple[0], 2304, 896, 64);
    tensor(p + "ffn_up_exps.weight", tuple[1], 2304, 896, 64);
    tensor(p + "ffn_down_exps.weight", tuple[2], 896, 2304, 64);
  }
  return c;
}
} // namespace hrx::loomify_gguf::testing::mellum
#endif
