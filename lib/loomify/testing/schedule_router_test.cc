// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/schedule_router.h"

#include "lib/serving/library_resources.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <set>

namespace hrx::loomify_gguf {
namespace {
std::vector<std::string_view> Keys(ScheduleFacts facts) {
  auto keys = SelectEarlyScheduleBindings(facts);
  return {keys.begin(), keys.end()};
}

TEST(ScheduleRouter, RetainsTheOrderedEarlyBindings) {
  const std::vector<std::string_view> shared{
      "llm.platform.normalization.flat_scaled_f16_prefill",
      "llm.platform.projection.cooperative_raw_singleton",
      "llm.platform.attention.paged16.enabled",
      "llm.platform.projection.singleton_qkv",
  };
  const struct {
    uint64_t capacity;
    std::string_view qwen3_binding;
  } qwen3[] = {
      {0, {}},
      {4, "llm.platform.projection.split_q8_t4"},
      {8, "llm.platform.projection.split_q8_t8"},
      {32, {}},
      {128, "llm.platform.projection.q4_0_attention_residual"},
  };
  for (const auto &[capacity, binding] : qwen3) {
    auto expected = shared;
    if (!binding.empty())
      expected.push_back(binding);
    EXPECT_EQ(Keys({"amdgpu:gfx1151", "qwen3", capacity}), expected);
    EXPECT_TRUE(Keys({"amdgpu:gfx11-generic", "qwen3", capacity}).empty());
  }
  const auto large = Keys({"amdgpu:gfx1151", "qwen3", 512});
  EXPECT_EQ(large, (std::vector<std::string_view>{
                       shared[0],
                       shared[1],
                       "llm.platform.projection.checked_gated_prefill",
                       "llm.platform.projection.donor_q4_prefill_shapes",
                       "llm.platform.projection.donor_q4_plain_m256_p256_k2048",
                       "llm.platform.projection.donor_swiglu_m256_p256_k2048",
                       shared[2],
                       shared[3],
                       "llm.platform.attention.direct_flash2",
                       "llm.platform.projection.donor_swiglu_m256_k4096_n12288",
                       "llm.platform.projection.donor_q6_m256_p256_k2560",
                   }));
  EXPECT_EQ(Keys({"amdgpu:gfx1151", "llama", 512}),
            (std::vector<std::string_view>{
                shared[0],
                shared[1],
                "llm.platform.projection.checked_gated_prefill",
                "llm.platform.projection.donor_q4_prefill_shapes",
                "llm.platform.projection.donor_q4_plain_m256_p256_k2048",
                "llm.platform.projection.donor_swiglu_m256_p256_k2048",
                shared[2],
                shared[3],
                "llm.platform.attention.direct_flash2",
                "llm.platform.projection.donor_swiglu_m256",
                "llm.platform.projection.donor_q6_m256",
                "llm.platform.attention.llama_short_split",
                "llm.platform.attention.llama_direct_value_cache",
                "llm.platform.attention.llama_fused_rope",
                "llm.platform.projection.donor_q4_down_m256",
                "llm.platform.projection.donor_q4_plain_m256",
            }));
}

TEST(ScheduleRouter, EachBindingKeyHasOneWinner) {
  for (auto family : {"llama", "qwen2", "qwen3", "gemma4", "lfm2"}) {
    for (uint64_t rows : {0, 4, 8, 32, 128, 512}) {
      SCOPED_TRACE(family);
      SCOPED_TRACE(rows);
      const auto keys = Keys({"amdgpu:gfx1151", family, rows});
      EXPECT_EQ(std::set<std::string_view>(keys.begin(), keys.end()).size(),
                keys.size());
    }
  }
}

TEST(ScheduleRouter, AddsIndexedExpertsOnlyForMatchingOrderedOperands) {
  model::ModelDescriptor model;
  model.routed_experts.emplace();
  model.routed_experts->experts_per_token = 8;
  const auto weight = [](const char *role, uint32_t codec, int64_t k,
                         int64_t n) {
    model::TensorBinding binding;
    binding.role = role;
    binding.tensor.storage_type = codec;
    binding.tensor.rank = 3;
    binding.tensor.normalized_extents = {k, n, 256, 1};
    return binding;
  };
  auto &layer = model.layers.emplace_back();
  layer.tensors = {weight("expert_gate", 12, 2048, 512),
                   weight("expert_up", 12, 2048, 512),
                   weight("expert_down", 14, 512, 2048)};
  const auto products = [&](std::string_view platform) {
    return PlanSchedules(model, {platform, "unrelated_family", 512}, 4096, {},
                         true, {64, 512})
        .products;
  };
  const std::vector<const char *> expected{resources::kGfx11IndexedExpertsR8};
  EXPECT_EQ(products("amdgpu:gfx11-generic"), expected);
  EXPECT_EQ(products("amdgpu:gfx1151"), expected);
  EXPECT_TRUE(products("vm").empty());
  layer.tensors[2].tensor.storage_type = 12;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  layer.tensors[2].tensor.storage_type = 13;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  layer.tensors[2].tensor.storage_type = 14;
  layer.tensors[0].tensor.storage_type = 14;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  layer.tensors[0].tensor.storage_type = 12;
  layer.tensors[1].tensor.normalized_extents[1] = 768;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  layer.tensors[1].tensor.normalized_extents[1] = 512;
  model.routed_experts->experts_per_token = 6;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
}

TEST(ScheduleRouter, DistinguishesLayerTuplesAndKeepsUnknownProducts) {
  const std::vector<const char *> products = {
      resources::kGfx11AttentionDecode, resources::kGfx11AttentionH256Schedule,
      resources::kGfx11AttentionH512Schedule,
      resources::kGfx11AttentionH128Gqa2};
  model::ModelDescriptor model;
  model.family = "llama";
  model.key_head_width = model.value_head_width = 128;
  model::LayerDescriptor layer;
  layer.query_heads = 32;
  layer.kv_heads = 8;
  const auto weight = [](const char *role, uint32_t codec, int64_t n) {
    model::TensorBinding binding;
    binding.role = role;
    binding.tensor.storage_type = codec;
    binding.tensor.rank = 2;
    binding.tensor.normalized_extents = {4096, n, 1, 1};
    return binding;
  };
  layer.tensors = {weight("query", 12, 4096),  weight("key", 12, 1024),
                   weight("value", 14, 1024),  weight("ffn_gate", 12, 8192),
                   weight("ffn_up", 14, 8192), weight("ffn_down", 14, 4096)};
  layer.tensors.back().tensor.normalized_extents[0] = 8192;
  model.layers.push_back(layer);
  layer.index = 1;
  layer.tensors[0].tensor.storage_type = 14;
  layer.tensors[2].tensor.storage_type = 12;
  layer.tensors[3].tensor.storage_type = 14;
  layer.tensors[4].tensor.storage_type = 12;
  model.layers.push_back(layer);
  ScheduleFacts facts{"amdgpu:gfx1151", "llama", 512};
  const auto plan =
      PlanSchedules(model, facts, 4096, products, true, {128, 512});
  EXPECT_EQ(plan.products, (std::vector<const char *>{
                               resources::kGfx11AttentionDecode,
                               resources::kGfx11AttentionH128Gqa2,
                           }));
  EXPECT_EQ(plan.route_layers.at(
                "decode:1:4096:qkv:query=12x4096x4096:key=12x4096x1024:"
                "value=14x4096x1024"),
            std::vector<uint32_t>{0});
  EXPECT_EQ(plan.route_layers.at(
                "decode:1:4096:qkv:query=14x4096x4096:key=12x4096x1024:"
                "value=12x4096x1024"),
            std::vector<uint32_t>{1});
  EXPECT_EQ(
      plan.route_layers.at("prefill:128:4096:gated_ffn:ffn_gate=12x4096x8192:"
                           "ffn_up=14x4096x8192:ffn_down=14x8192x4096"),
      std::vector<uint32_t>{0});
  EXPECT_EQ(
      plan.route_layers.at("prefill:128:4096:gated_ffn:ffn_gate=14x4096x8192:"
                           "ffn_up=12x4096x8192:ffn_down=14x8192x4096"),
      std::vector<uint32_t>{1});
  facts.prefill_capacity = 128;
  EXPECT_EQ(
      PlanSchedules(model, facts, 4096, products, true, {512}).route_layers,
      PlanSchedules(model, facts, 4096, products, true).route_layers);
  facts.prefill_capacity = 512;
  EXPECT_EQ(PlanSchedules(model, facts, 4096, products, false).products,
            products);
  model.layers.back().value_head_width = 256;
  EXPECT_EQ(PlanSchedules(model, facts, 4096, products, true).products,
            products);

  for (auto &attention : model.layers)
    attention.key_head_width = attention.value_head_width = 64;
  for (auto family : {"lfm2", "qwen2", "qwen3"}) {
    model.family = family;
    EXPECT_EQ(PlanSchedules(model, {facts.platform, family, 512}, 4096,
                            products, true)
                  .products,
              plan.products);
  }
  model.family = "gemma4";
  model.layers[0].key_head_width = model.layers[0].value_head_width = 256;
  model.layers[1].key_head_width = model.layers[1].value_head_width = 512;
  EXPECT_EQ(
      PlanSchedules(model, {facts.platform, "gemma4", 512}, 4096, products,
                    true)
          .products,
      (std::vector<const char *>{resources::kGfx11AttentionDecode,
                                 resources::kGfx11AttentionH512Schedule}));
  model.layers[0].key_head_width = model.layers[0].value_head_width = 128;
  EXPECT_EQ(PlanSchedules(model, {facts.platform, "gemma4", 512}, 4096,
                          products, true)
                .products,
            (std::vector<const char *>{resources::kGfx11AttentionDecode,
                                       resources::kGfx11AttentionH512Schedule,
                                       resources::kGfx11AttentionH128Gqa2}));
}
} // namespace
} // namespace hrx::loomify_gguf
