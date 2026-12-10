// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_GPTOSS_FIXTURE_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_GPTOSS_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
namespace hrx::loomify_gguf::testing::gptoss {
inline model::GgufCatalog Catalog(uint32_t layers = 2, uint64_t vocab = 256) {
  model::GgufCatalog c;
  c.architecture = "gpt-oss";
  c.name = "GPT-OSS header fixture";
  for (auto [k, v] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", layers},
           {"embedding_length", 2880},
           {"context_length", 131072},
           {"feed_forward_length", 2880},
           {"attention.head_count", 64},
           {"attention.head_count_kv", 8},
           {"attention.key_length", 64},
           {"attention.value_length", 64},
           {"attention.sliding_window", 128},
           {"expert_count", 32},
           {"expert_used_count", 4},
           {"expert_feed_forward_length", 2880},
           {"rope.scaling.original_context_length", 4096}})
    c.metadata.push_back({std::string("gpt-oss.") + k, 4, v});
  c.metadata.push_back({"gpt-oss.rope.freq_base", 6, 150000.0});
  c.metadata.push_back({"gpt-oss.rope.scaling.type", 8, std::string("yarn")});
  c.metadata.push_back({"gpt-oss.rope.scaling.factor", 6, 32.0});
  c.metadata.push_back(
      {"gpt-oss.attention.layer_norm_rms_epsilon", 6, double(float(1e-5))});
  model::MetadataRecord vocabulary;
  vocabulary.key = "tokenizer.ggml.tokens";
  vocabulary.source_type = 9;
  vocabulary.element_type = 8;
  vocabulary.element_count = vocab;
  vocabulary.elements_omitted = true;
  c.metadata.push_back(vocabulary);
  uint64_t next = 4096;
  const auto tensor = [&](std::string name, uint32_t tag, uint64_t a,
                          uint64_t b = 1, uint64_t x = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = x != 1 ? 3 : b != 1 ? 2 : 1;
    t.normalized_extents = {int64_t(a), int64_t(b), int64_t(x), 1};
    t.storage_type = tag;
    if (!model::EncodedTensorByteSize(tag, a, b * x, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 6, 2880, vocab);
  tensor("output.weight", 8, 2880, vocab);
  tensor("output_norm.weight", 0, 2880);
  for (uint32_t i = 0; i < layers; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, 2880);
    tensor(p + "post_attention_norm.weight", 0, 2880);
    tensor(p + "attn_q.weight", 6, 2880, 4096);
    tensor(p + "attn_q.bias", 0, 4096);
    tensor(p + "attn_k.weight", 6, 2880, 512);
    tensor(p + "attn_k.bias", 0, 512);
    tensor(p + "attn_v.weight", 8, 2880, 512);
    tensor(p + "attn_v.bias", 0, 512);
    tensor(p + "attn_output.weight", 12, 4096, 2880);
    tensor(p + "attn_output.bias", 0, 2880);
    tensor(p + "attn_sinks.weight", 0, 64);
    tensor(p + "ffn_gate_inp.weight", 0, 2880, 32);
    tensor(p + "ffn_gate_inp.bias", 0, 32);
    for (const auto *role : {"gate", "up", "down"}) {
      tensor(p + "ffn_" + role + "_exps.weight", 39, 2880, 2880, 32);
      tensor(p + "ffn_" + role + "_exps.bias", 0, 2880, 32);
    }
  }
  return c;
}
} // namespace hrx::loomify_gguf::testing::gptoss
#endif
