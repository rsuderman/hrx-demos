// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/schedule_router.h"

#include "lib/serving/library_resources.h"
#include "tools/model/model_descriptor.h"
#include <algorithm>
#include <array>

namespace hrx::loomify_gguf {
namespace {

struct EarlyBindingRule {
  const char *key;
  std::string_view family = {};
  uint64_t capacity = 0;

  constexpr bool Matches(ScheduleFacts facts) const {
    return (family.empty() || family == facts.family) &&
           (capacity == 0 || capacity == facts.prefill_capacity);
  }
};

constexpr EarlyBindingRule kGfx1151Bindings[] = {
    {"llm.platform.normalization.flat_scaled_f16_prefill"},
    {"llm.platform.projection.cooperative_raw_singleton"},
    {"llm.platform.projection.checked_gated_prefill", {}, 512},
    {"llm.platform.projection.donor_q4_prefill_shapes", {}, 512},
    {"llm.platform.projection.donor_q4_plain_m256_p256_k2048", {}, 512},
    {"llm.platform.projection.donor_swiglu_m256_p256_k2048", {}, 512},
    {"llm.platform.attention.paged16.enabled"},
    {"llm.platform.projection.singleton_qkv"},
    {"llm.platform.projection.gemma4_singleton_gemv", "gemma4"},
    {"llm.platform.projection.raw_bulk_prefill", "gemma4"},
    {"llm.platform.projection.split_q8_t4", "qwen3", 4},
    {"llm.platform.projection.split_q8_t8", "qwen3", 8},
    {"llm.platform.projection.q4_0_attention_residual", "qwen3", 128},
    {"llm.platform.attention.direct_flash2", {}, 512},
    {"llm.platform.projection.donor_swiglu_m256", "llama", 512},
    {"llm.platform.projection.donor_swiglu_m256", "qwen2", 512},
    {"llm.platform.projection.donor_q6_m256", "llama", 512},
    {"llm.platform.projection.donor_q6_m256", "qwen2", 512},
    {"llm.platform.attention.llama_short_split", "llama"},
    {"llm.platform.attention.llama_direct_value_cache", "llama", 512},
    {"llm.platform.attention.llama_fused_rope", "llama", 512},
    {"llm.platform.projection.donor_q4_down_m256", "llama", 512},
    {"llm.platform.projection.donor_q4_plain_m256", "llama", 512},
    {"llm.platform.projection.donor_swiglu_m256_k4096_n12288", "qwen3", 512},
    {"llm.platform.projection.donor_q6_m256_p256_k2560", "qwen3", 512},
};

// The shared wide product provides H256 and H512 decode. The separate H256
// product supplies the non-Gemma WMMA prefill schedule.
struct AttentionProducts {
  bool narrow = false;
  bool wide = false;
  bool wmma_h256 = false;

  bool Includes(std::string_view product) const {
    if (product == resources::kGfx11AttentionH128Gqa2)
      return narrow;
    if (product == resources::kGfx11AttentionH512Schedule)
      return wide;
    if (product == resources::kGfx11AttentionH256Schedule)
      return wmma_h256;
    return true;
  }
};

AttentionProducts SelectAttentionProducts(const model::ModelDescriptor &model) {
  AttentionProducts selected;
  for (const auto &layer : model.layers) {
    if (layer.kind != model::LayerKind::kAttention)
      continue;
    const auto key =
        layer.key_head_width ? layer.key_head_width : model.key_head_width;
    const auto value = layer.value_head_width ? layer.value_head_width
                                              : model.value_head_width;
    if (key != value || (key != 64 && key != 128 && key != 256 && key != 512) ||
        !layer.query_heads || !layer.kv_heads)
      return {true, true, true};
    selected.narrow |= key <= 128;
    selected.wide |= key >= 256;
    selected.wmma_h256 |= key == 256 && model.family != "gemma4";
  }
  if (!selected.narrow && !selected.wide)
    return {true, true, true};
  return selected;
}

struct OperationRoles {
  std::string_view name;
  std::array<std::string_view, 3> operands;
};

constexpr OperationRoles kProjectionRoles[] = {
    {"qkv", {"query", "key", "value"}},
    {"gated_ffn", {"ffn_gate", "ffn_up", "ffn_down"}},
    {"routed_ffn", {"expert_gate", "expert_up", "expert_down"}},
    {"shared_ffn", {"shared_gate", "shared_up", "shared_down"}},
};

bool HasIndexedExpertsR8(const model::ModelDescriptor &model,
                         std::string_view platform) {
  if ((platform != "amdgpu:gfx11-generic" && platform != "amdgpu:gfx1151") ||
      !model.routed_experts || model.routed_experts->experts_per_token != 8)
    return false;
  const auto matches = [](const model::LayerDescriptor &layer,
                          std::string_view role, int64_t k, int64_t n,
                          uint32_t codec) {
    const auto it = std::find_if(
        layer.tensors.begin(), layer.tensors.end(),
        [role](const auto &binding) { return binding.role == role; });
    if (it == layer.tensors.end())
      return false;
    const auto &tensor = it->tensor;
    return tensor.rank == 3 && tensor.normalized_extents[0] == k &&
           tensor.normalized_extents[1] == n &&
           tensor.normalized_extents[2] == 256 && tensor.storage_type == codec;
  };
  return std::any_of(model.layers.begin(), model.layers.end(),
                     [&](const auto &layer) {
                       return matches(layer, "expert_gate", 2048, 512, 12) &&
                              matches(layer, "expert_up", 2048, 512, 12) &&
                              matches(layer, "expert_down", 512, 2048, 14);
                     });
}

std::string ProjectionSignature(const model::LayerDescriptor &layer,
                                const OperationRoles &roles) {
  std::string signature(roles.name);
  for (auto role : roles.operands) {
    const auto it =
        std::find_if(layer.tensors.begin(), layer.tensors.end(),
                     [&](const auto &binding) { return binding.role == role; });
    if (it == layer.tensors.end() || it->tensor.rank < 2)
      return {};
    const auto &tensor = it->tensor;
    signature.append(":").append(role).append("=").append(
        std::to_string(tensor.storage_type));
    for (uint32_t i = 0;
         i < tensor.rank && i < tensor.normalized_extents.size(); ++i) {
      signature.append("x").append(
          std::to_string(tensor.normalized_extents[i]));
    }
  }
  return signature;
}

} // namespace

std::vector<const char *> SelectEarlyScheduleBindings(ScheduleFacts facts) {
  std::vector<const char *> bindings;
  if (facts.platform != "amdgpu:gfx1151")
    return bindings;
  for (const auto &rule : kGfx1151Bindings) {
    if (rule.Matches(facts))
      bindings.push_back(rule.key);
  }
  return bindings;
}

SchedulePlan PlanSchedules(const model::ModelDescriptor &model,
                           ScheduleFacts facts, uint64_t context_capacity,
                           const std::vector<const char *> &stock_products,
                           bool selective_platform_products,
                           const std::vector<uint64_t> &prefill_buckets) {
  SchedulePlan plan{
      .products = stock_products,
      .early_bindings = SelectEarlyScheduleBindings(facts),
      .route_layers = {},
  };
  if (selective_platform_products) {
    const auto selected = SelectAttentionProducts(model);
    plan.products.erase(
        std::remove_if(plan.products.begin(), plan.products.end(),
                       [&](const char *product) {
                         return product && !selected.Includes(product);
                       }),
        plan.products.end());
  }
  if (HasIndexedExpertsR8(model, facts.platform))
    plan.products.push_back(resources::kGfx11IndexedExpertsR8);
  const auto add = [&](std::string_view operation, uint32_t layer,
                       uint64_t rows, std::string_view phase) {
    std::string key(phase);
    key.append(":")
        .append(std::to_string(rows))
        .append(":")
        .append(std::to_string(context_capacity))
        .append(":")
        .append(operation);
    plan.route_layers[std::move(key)].push_back(layer);
  };
  const auto add_operation = [&](std::string_view operation, uint32_t layer) {
    add(operation, layer, 1, "decode");
    add(operation, layer, facts.prefill_capacity, "prefill");
    for (uint64_t rows : prefill_buckets) {
      // Larger public buckets forward to the configured full-prefill body.
      if (rows < facts.prefill_capacity)
        add(operation, layer, rows, "prefill");
    }
  };
  for (const auto &layer : model.layers) {
    for (const auto &operation : kProjectionRoles) {
      const auto signature = ProjectionSignature(layer, operation);
      if (!signature.empty())
        add_operation(signature, layer.index);
    }
    if (layer.kind == model::LayerKind::kAttention) {
      const auto h =
          layer.key_head_width ? layer.key_head_width : model.key_head_width;
      const auto vh = layer.value_head_width ? layer.value_head_width
                                             : model.value_head_width;
      const auto signature = "attention:" + std::to_string(h) + ":" +
                             std::to_string(vh) + ":" +
                             std::to_string(layer.query_heads) + ":" +
                             std::to_string(layer.kv_heads) + ":" +
                             std::to_string(layer.attention_window);
      add_operation(signature, layer.index);
    }
  }
  return plan;
}

} // namespace hrx::loomify_gguf
