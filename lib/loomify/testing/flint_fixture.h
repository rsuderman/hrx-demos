// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_FLINT_FIXTURE_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_FLINT_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <cstdlib>
#include <string>
#include <utility>
namespace hrx::loomify_gguf::testing::flint {
inline model::GgufCatalog Catalog(bool bf16_router = false) {
  model::GgufCatalog c;
  c.architecture = "flint";
  c.name = "Flint structural fixture";
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 4},
           {"embedding_length", 2048},
           {"context_length", 262144},
           {"feed_forward_length", 6144},
           {"attention.head_count", 32},
           {"attention.head_count_kv", 4},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"expert_count", 256},
           {"expert_used_count", 6},
           {"expert_feed_forward_length", 512},
           {"expert_shared_feed_forward_length", 1024},
           {"expert_shared_count", 2},
           {"leading_dense_block_count", 2},
           {"expert_gating_func", 2},
           {"attention.sliding_window", 513}})
    c.metadata.push_back({std::string("flint.") + key, 4, value});
  c.metadata.push_back({"flint.rope.freq_base", 6, 10000.0});
  c.metadata.push_back({"flint.attention.layer_norm_rms_epsilon", 6, 1e-6});
  c.metadata.push_back({"flint.expert_weights_scale", 6, 1.0});
  c.metadata.push_back({"flint.expert_weights_norm", 7, true});
  for (const auto *key :
       {"attention.sliding_window_pattern", "attention.rope_pattern"}) {
    model::MetadataRecord f;
    f.key = std::string("flint.") + key;
    f.source_type = 9;
    f.element_type = 7;
    f.element_count = 4;
    f.elements = {false, false, true, false};
    c.metadata.push_back(f);
  }
  model::MetadataRecord vocab;
  vocab.key = "tokenizer.ggml.tokens";
  vocab.source_type = 9;
  vocab.element_type = 8;
  vocab.element_count = 150144;
  vocab.elements_omitted = true;
  c.metadata.push_back(vocab);
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t a, uint64_t b = 1,
                    uint64_t x = 1) {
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
  tensor("token_embd.weight", 8, 2048, 150144);
  tensor("output.weight", 8, 2048, 150144);
  tensor("output_norm.weight", 0, 2048);
  for (uint32_t i = 0; i < 4; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, 2048);
    tensor(p + "ffn_norm.weight", 0, 2048);
    tensor(p + "attn_q_norm.weight", 0, 128);
    tensor(p + "attn_k_norm.weight", 0, 128);
    tensor(p + "attn_q.weight", 8, 2048, 4096);
    tensor(p + "attn_k.weight", 8, 2048, 512);
    tensor(p + "attn_v.weight", 8, 2048, 512);
    tensor(p + "attn_output.weight", 8, 4096, 2048);
    tensor(p + "attn_sinks.weight", 0, 32);
    const uint32_t tag = bf16_router ? 8 : 12;
    if (i < 2) {
      tensor(p + "ffn_gate.weight", tag, 2048, 6144);
      tensor(p + "ffn_up.weight", tag, 2048, 6144);
      tensor(p + "ffn_down.weight", tag, 6144, 2048);
    } else {
      tensor(p + "ffn_gate_inp.weight", bf16_router ? 30 : 0, 2048, 256);
      tensor(p + "ffn_gate_exps.weight", tag, 2048, 512, 256);
      tensor(p + "ffn_up_exps.weight", tag, 2048, 512, 256);
      tensor(p + "ffn_down_exps.weight", tag, 512, 2048, 256);
      tensor(p + "ffn_gate_shexp.weight", 8, 2048, 1024);
      tensor(p + "ffn_up_shexp.weight", 8, 2048, 1024);
      tensor(p + "ffn_down_shexp.weight", 8, 1024, 2048);
    }
  }
  return c;
}
} // namespace hrx::loomify_gguf::testing::flint
#endif
