// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_TOOLS_MODEL_TESTING_SMOLLM3_FIXTURE_H_
#define HRX_SOLUTIONS_TOOLS_MODEL_TESTING_SMOLLM3_FIXTURE_H_
#include "tools/model/gguf_catalog.h"
#include <cstdlib>
namespace hrx::model::testing {
// Synthetic tensor directory with the real profile's dimensions and the
// consumed late-layer IQ4_XS roles. No payload bytes or tokenizer are required.
inline GgufCatalog SmolLm3Catalog(uint32_t layers = 36, uint64_t hidden = 2048,
                                  uint64_t ffn = 11008,
                                  uint64_t query_heads = 16,
                                  uint64_t kv_heads = 4,
                                  uint64_t vocabulary = 128256,
                                  uint32_t embedding_tag = 14) {
  GgufCatalog c;
  c.architecture = "smollm3";
  c.name = "SmolLM3 numerical configuration fixture";
  auto integer = [&](const char *key, uint64_t value) {
    c.metadata.push_back({"smollm3." + std::string(key), 4, value});
  };
  integer("block_count", layers);
  integer("embedding_length", hidden);
  integer("feed_forward_length", ffn);
  integer("context_length", 131072);
  integer("attention.head_count", query_heads);
  integer("attention.head_count_kv", kv_heads);
  integer("attention.key_length", 128);
  integer("attention.value_length", 128);
  integer("rope.dimension_count", 128);
  integer("vocab_size", vocabulary);
  c.metadata.push_back({"smollm3.attention.layer_norm_rms_epsilon", 6, 1e-6});
  c.metadata.push_back({"smollm3.rope.freq_base", 6, 5000000.0});
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, int64_t a, int64_t b = 1) {
    TensorRecord t;
    t.name = std::move(name);
    t.rank = b == 1 ? 1 : 2;
    t.normalized_extents = {a, b, 1, 1};
    t.storage_type = tag;
    if (!EncodedTensorByteSize(tag, a, b, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    c.tensors.push_back(std::move(t));
  };
  tensor("token_embd.weight", embedding_tag, hidden, vocabulary);
  tensor("output_norm.weight", 0, hidden);
  for (uint32_t i = 0; i < layers; ++i) {
    const auto prefix = "blk." + std::to_string(i) + ".";
    const bool iq = i == 27 || i == 28 || i == 29 || i == 31 || i == 32;
    tensor(prefix + "attn_norm.weight", 0, hidden);
    tensor(prefix + "ffn_norm.weight", 0, hidden);
    tensor(prefix + "attn_q.weight", iq ? 23 : (i % 2 ? 13 : 12), hidden,
           query_heads * 128);
    tensor(prefix + "attn_k.weight", iq ? 23 : 12, hidden, kv_heads * 128);
    tensor(prefix + "attn_v.weight", 12, hidden, kv_heads * 128);
    tensor(prefix + "attn_output.weight", 12, query_heads * 128, hidden);
    tensor(prefix + "ffn_gate.weight", iq ? 23 : 12, hidden, ffn);
    tensor(prefix + "ffn_up.weight", iq ? 23 : 13, hidden, ffn);
    tensor(prefix + "ffn_down.weight", 12 + i % 3, ffn, hidden);
  }
  return c;
}
} // namespace hrx::model::testing
#endif
