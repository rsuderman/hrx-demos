// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_LFM2MOE_FIXTURE_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_LFM2MOE_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <algorithm>
#include <cstdlib>
namespace hrx::loomify_gguf::testing {
inline model::GgufCatalog Lfm2MoeCatalog(uint64_t leading_dense_layers = 2,
                                         uint64_t experts = 64,
                                         uint64_t fanout = 4,
                                         uint64_t expert_width = 1536) {
  model::GgufCatalog c;
  c.architecture = "lfm2moe";
  c.name = "LFM2.5MoE constructed fixture";
  for (auto v : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 40},
           {"embedding_length", 2048},
           {"context_length", 131072},
           {"feed_forward_length", 11776},
           {"attention.head_count", 32},
           {"vocab_size", 128000},
           {"shortconv.l_cache", 3},
           {"expert_count", experts},
           {"expert_used_count", fanout},
           {"expert_feed_forward_length", expert_width},
           {"leading_dense_block_count", leading_dense_layers},
           {"expert_gating_func", 2}})
    c.metadata.push_back({std::string("lfm2moe.") + v.first, 4, v.second});
  c.metadata.push_back({"lfm2moe.attention.layer_norm_rms_epsilon", 6,
                        double(9.999999747378752e-6)});
  c.metadata.push_back({"lfm2moe.rope.freq_base", 6, double(1e7)});
  model::MetadataRecord kv;
  kv.key = "lfm2moe.attention.head_count_kv";
  kv.source_type = 9;
  kv.element_type = 4;
  kv.element_count = 40;
  for (int i = 0; i < 40; ++i)
    kv.elements.push_back(uint64_t(i % 4 == 2 ? 8 : 0));
  c.metadata.push_back(kv);
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t a, uint64_t b = 1,
                    uint64_t x = 1) {
    model::TensorRecord t;
    t.name = name;
    t.rank = x != 1 ? 3 : b != 1 ? 2 : 1;
    t.storage_type = tag;
    t.normalized_extents = {int64_t(a), int64_t(b), int64_t(x), 1};
    if (!model::EncodedTensorByteSize(tag, a, b * x, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 14, 2048, 128000);
  tensor("token_embd_norm.weight", 0, 2048);
  for (int i = 0; i < 40; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, 2048);
    tensor(p + "ffn_norm.weight", 0, 2048);
    if (static_cast<uint64_t>(i) < leading_dense_layers) {
      tensor(p + "ffn_gate.weight", 12, 2048, 11776);
      tensor(p + "ffn_up.weight", 12, 2048, 11776);
      tensor(p + "ffn_down.weight", 14, 11776, 2048);
    } else {
      const std::vector<int> q6 = {2,  3,  4,  7,  10, 13, 16, 19, 22,
                                   25, 28, 31, 34, 35, 36, 37, 38, 39};
      tensor(p + "ffn_gate_inp.weight", 0, 2048, experts);
      tensor(p + "exp_probs_b.bias", 0, experts);
      tensor(p + "ffn_gate_exps.weight", 12, 2048, expert_width, experts);
      tensor(p + "ffn_up_exps.weight", 12, 2048, expert_width, experts);
      tensor(p + "ffn_down_exps.weight",
             std::find(q6.begin(), q6.end(), i) != q6.end() ? 14 : 12,
             expert_width, 2048, experts);
    }
    if (i % 4 == 2) {
      tensor(p + "attn_q.weight", 12, 2048, 2048);
      tensor(p + "attn_k.weight", 12, 2048, 512);
      tensor(p + "attn_v.weight",
             i == 2 || i == 14 || i == 26 || i == 34 || i == 38 ? 14 : 12, 2048,
             512);
      tensor(p + "attn_output.weight", 12, 2048, 2048);
      tensor(p + "attn_q_norm.weight", 0, 64);
      tensor(p + "attn_k_norm.weight", 0, 64);
    } else {
      tensor(p + "shortconv.conv.weight", 0, 3, 2048);
      tensor(p + "shortconv.in_proj.weight", 12, 2048, 6144);
      tensor(p + "shortconv.out_proj.weight", 12, 2048, 2048);
    }
  }
  c.file_size = next;
  return c;
}
} // namespace hrx::loomify_gguf::testing
#endif
