// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_TOOLS_MODEL_TESTING_SMOLLM3_FIXTURE_H_
#define HRX_SOLUTIONS_TOOLS_MODEL_TESTING_SMOLLM3_FIXTURE_H_
#include "tools/model/gguf_catalog.h"
#include <cstdlib>
namespace hrx::model::testing {
// Synthetic tensor directory with the real profile's dimensions and the
// consumed late-layer IQ4_XS roles. No payload bytes or tokenizer are required.
inline GgufCatalog SmolLm3Catalog(uint32_t layers = 36) {
  GgufCatalog c;
  c.architecture = "smollm3";
  c.name = "SmolLM3 numerical configuration fixture";
  auto integer = [&](const char *key, uint64_t value) {
    c.metadata.push_back({"smollm3." + std::string(key), 4, value});
  };
  integer("block_count", layers);
  integer("embedding_length", 2048);
  integer("feed_forward_length", 11008);
  integer("context_length", 131072);
  integer("attention.head_count", 16);
  integer("attention.head_count_kv", 4);
  integer("attention.key_length", 128);
  integer("attention.value_length", 128);
  integer("rope.dimension_count", 128);
  integer("vocab_size", 128256);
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
  tensor("token_embd.weight", 14, 2048, 128256);
  tensor("output_norm.weight", 0, 2048);
  for (uint32_t i = 0; i < layers; ++i) {
    const auto prefix = "blk." + std::to_string(i) + ".";
    const bool iq = i == 27 || i == 28 || i == 29 || i == 31 || i == 32;
    tensor(prefix + "attn_norm.weight", 0, 2048);
    tensor(prefix + "ffn_norm.weight", 0, 2048);
    tensor(prefix + "attn_q.weight", iq ? 23 : (i % 2 ? 13 : 12), 2048, 2048);
    tensor(prefix + "attn_k.weight", iq ? 23 : 12, 2048, 512);
    tensor(prefix + "attn_v.weight", 12, 2048, 512);
    tensor(prefix + "attn_output.weight", 12, 2048, 2048);
    tensor(prefix + "ffn_gate.weight", iq ? 23 : 12, 2048, 11008);
    tensor(prefix + "ffn_up.weight", iq ? 23 : 13, 2048, 11008);
    tensor(prefix + "ffn_down.weight", 12 + i % 3, 11008, 2048);
  }
  return c;
}
} // namespace hrx::model::testing
#endif
