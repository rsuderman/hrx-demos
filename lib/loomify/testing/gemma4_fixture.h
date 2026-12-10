// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_GEMMA4_FIXTURE_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TESTING_GEMMA4_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <algorithm>
#include <cstdlib>
namespace hrx::loomify_gguf::testing {
inline model::GgufCatalog Gemma4Catalog() {
  model::GgufCatalog c;
  c.architecture = "gemma4";
  c.name = "Gemma4 routed constructed fixture";
  for (auto v : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 30},
           {"expert_count", 128},
           {"expert_used_count", 8},
           {"expert_feed_forward_length", 704},
           {"embedding_length", 2816},
           {"context_length", 262144},
           {"feed_forward_length", 2112},
           {"attention.head_count", 16},
           {"vocab_size", 262144},
           {"attention.key_length", 512},
           {"attention.value_length", 512},
           {"rope.dimension_count", 512},
           {"attention.key_length_swa", 256},
           {"attention.value_length_swa", 256},
           {"rope.dimension_count_swa", 256},
           {"attention.sliding_window", 1024},
           {"attention.shared_kv_layers", 0},
           {"embedding_length_per_layer_input", 0}})
    c.metadata.push_back({std::string("gemma4.") + v.first, 4, v.second});
  for (auto v : std::vector<std::pair<const char *, double>>{
           {"rope.freq_base", 1e6},
           {"rope.freq_base_swa", 1e4},
           {"attention.layer_norm_rms_epsilon", 9.999999974752427e-7},
           {"final_logit_softcapping", 30}})
    c.metadata.push_back({std::string("gemma4.") + v.first, 6, v.second});
  model::MetadataRecord kv, local;
  kv.key = "gemma4.attention.head_count_kv";
  local.key = "gemma4.attention.sliding_window_pattern";
  kv.source_type = local.source_type = 9;
  kv.element_type = 4;
  local.element_type = 7;
  kv.element_count = local.element_count = 30;
  for (int i = 0; i < 30; ++i) {
    kv.elements.push_back(uint64_t(i % 6 == 5 ? 2 : 8));
    local.elements.push_back(i % 6 != 5);
  }
  c.metadata.push_back(kv);
  c.metadata.push_back(local);
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t a, uint64_t b = 1,
                    uint64_t experts = 1) {
    model::TensorRecord t;
    t.name = name;
    t.rank = experts != 1 ? 3 : (b == 1 ? 1 : 2);
    t.storage_type = tag;
    t.normalized_extents = {int64_t(a), int64_t(b), int64_t(experts), 1};
    if (!model::EncodedTensorByteSize(tag, a, b * experts, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 14, 2816, 262144);
  tensor("output_norm.weight", 0, 2816);
  tensor("rope_freqs.weight", 0, 256);
  const std::vector<int> down8 = {0,  1,  2,  5,  8,  11, 14,
                                  17, 20, 23, 26, 27, 28, 29};
  const std::vector<int> value6 = {0,  1,  2,  6,  9,  13, 16,
                                   20, 24, 25, 26, 27, 28};
  for (int i = 0; i < 30; ++i) {
    const bool local = i % 6 != 5;
    const uint64_t H = local ? 256 : 512, KH = local ? 8 : 2, Q = 16 * H,
                   KV = KH * H;
    auto p = "blk." + std::to_string(i) + ".";
    for (const char *n : {"attn_norm.weight", "post_attention_norm.weight",
                          "ffn_norm.weight", "post_ffw_norm.weight",
                          "pre_ffw_norm_2.weight", "post_ffw_norm_1.weight",
                          "post_ffw_norm_2.weight", "ffn_gate_inp.scale"})
      tensor(p + n, 0, 2816);
    tensor(p + "layer_output_scale.weight", 0, 1);
    tensor(p + "attn_q_norm.weight", 0, H);
    tensor(p + "attn_k_norm.weight", 0, H);
    tensor(p + "attn_q.weight", 12, 2816, Q);
    tensor(p + "attn_k.weight", 12, 2816, KV);
    if (local)
      tensor(p + "attn_v.weight",
             std::find(value6.begin(), value6.end(), i) != value6.end() ? 14
                                                                        : 12,
             2816, KV);
    tensor(p + "attn_output.weight", 12, Q, 2816);
    tensor(p + "ffn_gate.weight", 12, 2816, 2112);
    tensor(p + "ffn_up.weight", 12, 2816, 2112);
    tensor(p + "ffn_down.weight",
           std::find(down8.begin(), down8.end(), i) != down8.end() ? 8 : 6,
           2112, 2816);
    tensor(p + "ffn_gate_inp.weight", 0, 2816, 128);
    tensor(p + "ffn_down_exps.scale", 0, 128);
    tensor(p + "ffn_gate_up_exps.weight", 12, 2816, 1408, 128);
    tensor(p + "ffn_down_exps.weight",
           std::find(down8.begin(), down8.end(), i) != down8.end() ? 8 : 6, 704,
           2816, 128);
  }
  c.file_size = next;
  return c;
}
// Dense PLE/shared-KV profile: stored consumer K/V remain part of the catalog.
inline model::GgufCatalog Gemma4LayerInputCatalog(bool small = false,
                                                  bool publication = false) {
  auto c = Gemma4Catalog();
  c.name = "Gemma4 dense layer-input constructed fixture";
  c.tensors.clear();
  const uint64_t E = small ? 1536 : 2560, L = small ? 35 : 42;
  const uint64_t period = small ? 5 : 6, heads = small ? 1 : 2;
  for (auto &f : c.metadata) {
    for (const auto &v : std::vector<std::pair<const char *, uint64_t>>{
             {"block_count", L},
             {"embedding_length", E},
             {"feed_forward_length", 10240},
             {"attention.head_count", 8},
             {"attention.sliding_window", 512},
             {"attention.shared_kv_layers", small ? 20u : 18u},
             {"embedding_length_per_layer_input", 256},
             {"expert_count", 0}})
      if (f.key == std::string("gemma4.") + v.first)
        f.scalar = v.second;
    if (f.key == "gemma4.attention.head_count_kv") {
      f.source_type = 4;
      f.scalar = heads;
      f.elements.clear();
      f.element_count = 0;
    }
    if (f.key == "gemma4.attention.sliding_window_pattern") {
      f.elements.clear();
      f.element_count = L;
      for (int i = 0; i < int(L); ++i)
        f.elements.push_back(i % period != period - 1);
    }
  }
  if (small) {
    for (auto &f : c.metadata)
      if (f.key == "gemma4.feed_forward_length") {
        f.source_type = 9;
        f.element_type = 4;
        f.element_count = L;
        f.elements.clear();
        for (uint64_t i = 0; i < L; ++i)
          f.elements.push_back(uint64_t(i < 15 ? 6144 : 12288));
      }
  }
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t a,
                    uint64_t b = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = b == 1 ? 1 : 2;
    t.storage_type = tag;
    t.normalized_extents = {int64_t(a), int64_t(b), 1, 1};
    if (!model::EncodedTensorByteSize(tag, a, b, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 8, E, 262144);
  tensor("output_norm.weight", 0, E);
  tensor("rope_freqs.weight", 0, 256);
  tensor("per_layer_model_proj.weight", 30, E, L * 256);
  tensor("per_layer_token_embd.weight", publication ? 13 : 8, L * 256, 262144);
  tensor("per_layer_proj_norm.weight", 0, 256);
  for (int i = 0; i < int(L); ++i) {
    const uint64_t H = i % period == period - 1 ? 512 : 256;
    const uint64_t F = small ? (i < 15 ? 6144 : 12288) : 10240;
    const auto p = "blk." + std::to_string(i) + ".";
    for (const char *n :
         {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
          "post_ffw_norm.weight", "post_norm.weight"})
      tensor(p + n, 0, E);
    tensor(p + "layer_output_scale.weight", 0, 1);
    tensor(p + "attn_q_norm.weight", 0, H);
    tensor(p + "attn_k_norm.weight", 0, H);
    tensor(p + "attn_q.weight", 12, E, 8 * H);
    tensor(p + "attn_k.weight", 12, E, heads * H);
    tensor(p + "attn_v.weight", 14, E, heads * H);
    tensor(p + "attn_output.weight", 12, 8 * H, E);
    tensor(p + "ffn_gate.weight", 12, E, F);
    tensor(p + "ffn_up.weight", 12, E, F);
    tensor(p + "ffn_down.weight", 14, F, E);
    tensor(p + "inp_gate.weight", publication ? 0 : 12, E, 256);
    tensor(p + "proj.weight", publication ? 0 : 12, 256, E);
  }
  c.file_size = next;
  return c;
}
inline model::GgufCatalog Gemma4BoltCatalog() {
  return Gemma4LayerInputCatalog();
}
// Plain profiles share the family metadata, but carry no expert tensors.
inline model::GgufCatalog Gemma4DenseCatalog(bool large = false,
                                             uint32_t matrix_tag = 12,
                                             uint64_t layer_count = 0) {
  auto c = Gemma4Catalog();
  const uint64_t L = layer_count ? layer_count : (large ? 60 : 48),
                 E = large ? 5376 : 3840, F = large ? 21504 : 15360,
                 QH = large ? 32 : 16;
  c.name = "Gemma4 plain dense constructed fixture";
  c.metadata.erase(std::remove_if(c.metadata.begin(), c.metadata.end(),
                                  [](const auto &f) {
                                    return f.key.find("gemma4.expert_") == 0;
                                  }),
                   c.metadata.end());
  for (auto &f : c.metadata) {
    if (f.key == "gemma4.block_count")
      f.scalar = L;
    if (f.key == "gemma4.embedding_length")
      f.scalar = E;
    if (f.key == "gemma4.feed_forward_length")
      f.scalar = F;
    if (f.key == "gemma4.attention.head_count")
      f.scalar = QH;
    if (f.key == "gemma4.attention.head_count_kv" ||
        f.key == "gemma4.attention.sliding_window_pattern") {
      f.element_count = L;
      f.elements.clear();
      for (uint64_t i = 0; i < L; ++i)
        if (f.element_type == 7)
          f.elements.push_back(i % 6 != 5);
        else
          f.elements.push_back(
              uint64_t(i % 6 == 5 ? (large ? 4 : 1) : (large ? 16 : 8)));
    }
  }
  c.tensors.clear();
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t a,
                    uint64_t b = 1) {
    model::TensorRecord t;
    t.name = name;
    t.rank = b == 1 ? 1 : 2;
    t.storage_type = tag;
    t.normalized_extents = {int64_t(a), int64_t(b), 1, 1};
    if (!model::EncodedTensorByteSize(tag, a, b, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", matrix_tag, E, 262144);
  tensor("output_norm.weight", 0, E);
  tensor("rope_freqs.weight", 0, 256);
  for (uint64_t i = 0; i < L; ++i) {
    bool local = i % 6 != 5;
    uint64_t H = local ? 256 : 512,
             KH = local ? (large ? 16 : 8) : (large ? 4 : 1);
    auto p = "blk." + std::to_string(i) + ".";
    for (const char *n : {"attn_norm.weight", "post_attention_norm.weight",
                          "ffn_norm.weight", "post_ffw_norm.weight"})
      tensor(p + n, 0, E);
    tensor(p + "layer_output_scale.weight", 0, 1);
    tensor(p + "attn_q_norm.weight", 0, H);
    tensor(p + "attn_k_norm.weight", 0, H);
    tensor(p + "attn_q.weight", matrix_tag, E, QH * H);
    tensor(p + "attn_k.weight", matrix_tag, E, KH * H);
    const auto mixed = matrix_tag == 12 && i % 2 ? 14 : matrix_tag;
    if (local)
      tensor(p + "attn_v.weight", mixed, E, KH * H);
    tensor(p + "attn_output.weight", matrix_tag, QH * H, E);
    tensor(p + "ffn_gate.weight", matrix_tag, E, F);
    tensor(p + "ffn_up.weight", matrix_tag, E, F);
    tensor(p + "ffn_down.weight", mixed, F, E);
  }
  c.file_size = next;
  return c;
}
} // namespace hrx::loomify_gguf::testing
#endif
