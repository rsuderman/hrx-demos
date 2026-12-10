// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_TOOLS_MODEL_TESTING_INKLING2_FIXTURE_H_
#define HRX_SOLUTIONS_TOOLS_MODEL_TESTING_INKLING2_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <cstdlib>

namespace hrx::model::testing {
// Geometry and tensor directory of the selected Unsloth Mainline_Support file.
// Synthetic offsets only; neither weights nor tokenizer content are embedded.
inline GgufCatalog Inkling2Catalog(uint64_t logical_vocab = 200058,
                                   uint64_t padded_vocab = 201024,
                                   uint32_t nv_layers = 20) {
  GgufCatalog c;
  c.architecture = "inkling2_loop";
  c.name = "Inkling 2 Mini constructed directory";
  const std::string prefix = c.architecture + ".";
  for (const auto &v : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 24},
           {"embedding_length", 2304},
           {"context_length", 1048576},
           {"vocab_size", padded_vocab},
           {"vocab_size_unpadded", logical_vocab},
           {"feed_forward_length", 1152},
           {"expert_feed_forward_length", 1152},
           {"attention.head_count", 24},
           {"attention.head_count_kv", 8},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"attention.key_length_swa", 128},
           {"attention.value_length_swa", 128},
           {"rope.dimension_count", 0},
           {"attention.sliding_window", 1024},
           {"attention.relative_length", 16},
           {"attention.relative_extent", 1024},
           {"attention.log_scale_floor", 8192},
           {"shortconv.l_cache", 4},
           {"attn_res.block_size", 6},
           {"loop.start", 6},
           {"loop.end", 18},
           {"loop.count", 3},
           {"loop.gate_rank", 64},
           {"expert_count", 128},
           {"expert_used_count", 8}})
    c.metadata.push_back({prefix + v.first, 4, v.second});
  for (const auto &v : std::vector<std::pair<const char *, double>>{
           {"attention.layer_norm_rms_epsilon", 1e-6},
           {"attention.qk_clip", 22.627416610717773},
           {"attention.relative_clip", 8},
           {"attention.log_scale_alpha", .1},
           {"expert_weights_scale", 8},
           {"activation.situ_beta", 4},
           {"activation.situ_linear_beta", 25},
           {"final_logit_softcapping", 30}})
    c.metadata.push_back({prefix + v.first, 6, v.second});
  c.metadata.push_back({prefix + "loop.varying", 7, false});
  MetadataRecord pattern;
  pattern.key = prefix + "attention.sliding_window_pattern";
  pattern.source_type = 9;
  pattern.element_type = 7;
  pattern.element_count = 24;
  for (int i = 0; i < 24; ++i)
    pattern.elements.push_back(bool(i % 6 != 5));
  c.metadata.push_back(pattern);
  uint64_t next = 4096;
  auto tensor = [&](const std::string &name, uint32_t tag,
                    std::initializer_list<uint64_t> dims) {
    TensorRecord t;
    t.name = name;
    t.rank = dims.size();
    t.storage_type = tag;
    t.normalized_extents = {1, 1, 1, 1};
    uint64_t rows = 1;
    size_t i = 0;
    for (auto d : dims) {
      t.normalized_extents[i++] = d;
      if (i > 1)
        rows *= d;
    }
    if (!EncodedTensorByteSize(tag, *dims.begin(), rows, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(std::move(t));
  };
  tensor("token_embd.weight", 8, {2304, padded_vocab});
  tensor("token_embd_norm.weight", 0, {2304});
  tensor("output.weight", 8, {2304, padded_vocab});
  tensor("output_norm.weight", 0, {2304});
  tensor("output_res_query.weight", 0, {2304});
  for (int i = 0; i < 24; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    for (const auto *name : {"attn_q", "attn_gate"})
      tensor(p + name + ".weight", 8, {2304, 3072});
    for (const auto *name : {"attn_k", "attn_v"})
      tensor(p + name + ".weight", 8, {2304, 1024});
    tensor(p + "attn_output.weight", 8, {3072, 2304});
    tensor(p + "attn_q_clip.weight", 0, {128, 24});
    tensor(p + "attn_rel.weight", 8, {2304, 384});
    tensor(p + "attn_rel_bias.weight", 0, {16, 1024});
    tensor(p + "attn_rel_clip.weight", 0, {16, 24});
    tensor(p + "attn_sink_proj.weight", 30, {2304, 24});
    for (const auto *name : {"attn_k_conv", "attn_v_conv"})
      tensor(p + name + ".weight", 0, {4, 1024});
    for (const auto *name : {"attn_post_conv", "ffn_post_conv"})
      tensor(p + name + ".weight", 0, {4, 2304});
    if (i % 6 == 5) {
      for (const auto *name :
           {"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"})
        tensor(p + name + ".weight", 0, {2304});
      for (const auto *name : {"attn_k_conv_proj", "attn_v_conv_proj"})
        tensor(p + name + ".weight", 30, {2304, 32});
      tensor(p + "attn_res_query.weight", 0, {2304, 3});
    } else {
      tensor(p + "attn_norm.weight", 0, {2304});
      if (i)
        tensor(p + "attn_res_query.weight", 0, {2304});
    }
    tensor(p + "ffn_norm.weight", 0, {2304});
    tensor(p + "ffn_res_query.weight", 0, {2304});
    tensor(p + "ffn_gate_inp.weight", 0, {2304, 128});
    tensor(p + "exp_probs_b.bias", 0, {128});
    tensor(p + "ffn_gate_up_exps.weight", uint32_t(i) < nv_layers ? 40 : 8,
           {2304, 2304, 128});
    tensor(p + "ffn_down_exps.weight", uint32_t(i) < nv_layers ? 40 : 8,
           {1152, 2304, 128});
    if (uint32_t(i) < nv_layers) {
      tensor(p + "ffn_gate_up_exps.scale", 0, {128});
      tensor(p + "ffn_down_exps.scale", 0, {128});
    }
    if (i >= 6 && i < 18) {
      tensor(p + "loop_msg_query.weight", 0, {2304, 4});
      for (const char *kind : {"q", "k", "v", "ffn"}) {
        const auto ctrl = p + "loop_" + kind + "_ctrl_";
        tensor(ctrl + "down.weight", 0, {4608, 64});
        tensor(ctrl + "gain.weight", 0, {64, 2304});
        tensor(ctrl + "forget.weight", 0, {64, 2304});
      }
    }
  }
  return c;
}
} // namespace hrx::model::testing
#endif
