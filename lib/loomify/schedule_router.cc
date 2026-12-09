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
  uint64_t capacity = 0;
};

constexpr EarlyBindingRule kGfx1151Bindings[] = {
    {"llm.platform.normalization.flat_scaled_f16_prefill"},
    {"llm.platform.projection.cooperative_raw_singleton"},
    {"llm.platform.projection.decode_rows_enabled"},
    {"llm.platform.projection.checked_gated_prefill", 512},
    {"llm.platform.projection.donor_q4_prefill_shapes", 512},
    {"llm.platform.projection.m256", 512},
    {"llm.platform.attention.paged16.enabled"},
    {"llm.platform.projection.singleton_qkv"},
    // Gemma4 owns the PLE callers and checks their row, layout and codec
    // policy.
    {"llm.platform.projection.gemma4_singleton_gemv"},
    {"llm.platform.projection.raw_bulk_prefill"},
    // The projection consumers check the operand geometry and execution policy.
    {"llm.platform.projection.split_q8_t4", 4},
    {"llm.platform.projection.split_q8_t8", 8},
    {"llm.platform.projection.q4_0_attention_residual", 128},
    {"llm.platform.attention.direct_flash2", 512},
    // These Llama attention callers check head geometry and cache layout.
    {"llm.platform.attention.llama_short_split"},
    {"llm.platform.attention.llama_direct_value_cache", 512},
    {"llm.platform.attention.llama_fused_rope", 512},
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

bool HasH256Flash2(const model::ModelDescriptor &model, ScheduleFacts facts,
                   uint64_t context_capacity) {
  if ((facts.platform != "amdgpu:gfx11-generic" &&
       facts.platform != "amdgpu:gfx1151") ||
      facts.prefill_capacity < 128 || context_capacity > 32768)
    return false;
  return std::any_of(
      model.layers.begin(), model.layers.end(), [&](const auto &layer) {
        const auto key =
            layer.key_head_width ? layer.key_head_width : model.key_head_width;
        const auto value = layer.value_head_width ? layer.value_head_width
                                                  : model.value_head_width;
        return layer.kind == model::LayerKind::kAttention &&
               layer.attention_window == 0 && key == 256 && value == key &&
               layer.kv_heads >= 1 && layer.kv_heads <= 4 &&
               (layer.query_heads == 4 * layer.kv_heads ||
                layer.query_heads == 8 * layer.kv_heads);
      });
}

bool HasChunkedGdn(const model::ModelDescriptor &model, ScheduleFacts facts) {
  if ((facts.platform != "amdgpu:gfx11-generic" &&
       facts.platform != "amdgpu:gfx1151") ||
      facts.prefill_capacity < 128 || !model.ssm)
    return false;
  const auto &ssm = *model.ssm;
  // The wave32 scan uses H128, with complete head groups and an ordinary
  // single recurrent state. The Loom provider checks the live span length.
  return ssm.state_width == 128 && ssm.key_heads >= 16 &&
         ssm.key_heads % 16 == 0 && ssm.value_heads <= 48 &&
         ssm.value_heads > 0 && ssm.value_heads % ssm.key_heads == 0 &&
         std::any_of(model.layers.begin(), model.layers.end(),
                     [](const auto &layer) {
                       return layer.kind == model::LayerKind::kGatedDeltaNet;
                     });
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
  constexpr uint32_t q4_k = 12;
  constexpr uint32_t q6_k = 14;
  const auto weight = [](const model::LayerDescriptor &layer,
                         std::string_view role, uint32_t codec) {
    const auto it = std::find_if(
        layer.tensors.begin(), layer.tensors.end(),
        [role](const auto &binding) { return binding.role == role; });
    return it != layer.tensors.end() && it->tensor.rank == 3 &&
                   it->tensor.storage_type == codec
               ? &it->tensor
               : nullptr;
  };
  return std::any_of(
      model.layers.begin(), model.layers.end(), [&](const auto &layer) {
        const auto *gate = weight(layer, "expert_gate", q4_k);
        const auto *up = weight(layer, "expert_up", q4_k);
        const auto *down = weight(layer, "expert_down", q6_k);
        if (!gate || !up || !down)
          return false;
        const auto &[hidden, ffn, experts, unused] = gate->normalized_extents;
        const auto &down_shape = down->normalized_extents;
        // Match indexed_r8.loom: two gate/up waves and one down
        // wave, with complete Q4_K and Q6_K blocks.
        return hidden == 2048 && ffn >= 512 && ffn <= 1024 && ffn % 256 == 0 &&
               experts >= 64 && experts <= 256 && experts % 64 == 0 &&
               up->normalized_extents == gate->normalized_extents &&
               down_shape[0] == ffn && down_shape[1] == hidden &&
               down_shape[2] == experts;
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
    if (rule.capacity == 0 || rule.capacity == facts.prefill_capacity)
      bindings.push_back(rule.key);
  }
  return bindings;
}

std::vector<const char *>
SelectArchitectureProducts(std::string_view family,
                           const std::vector<const char *> &stock_products) {
  std::vector<const char *> products;
  products.reserve(stock_products.size());
  for (const char *product : stock_products) {
    const std::string_view path = product ? product : "";
    if (path == resources::kGfx11AttentionPaged16 && family != "gemma3" &&
        family != "gemma4" && family != "flint" && family != "spark2_5")
      continue;
    if (path == resources::kGfx11Inkling2 && family != "inkling2_loop")
      continue;
    products.push_back(product);
  }
  return products;
}

SchedulePlan PlanSchedules(const model::ModelDescriptor &model,
                           ScheduleFacts facts, uint64_t context_capacity,
                           const std::vector<const char *> &stock_products,
                           bool selective_platform_products,
                           const std::vector<uint64_t> &prefill_buckets) {
  SchedulePlan plan{
      .products = SelectArchitectureProducts(model.family, stock_products),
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
  if (HasH256Flash2(model, facts, context_capacity))
    plan.products.push_back(resources::kGfx11AttentionH256Flash2);
  if (HasChunkedGdn(model, facts))
    plan.products.push_back(resources::kGfx11ChunkedGdn);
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
