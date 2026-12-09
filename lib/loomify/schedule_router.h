// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_SCHEDULE_ROUTER_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_SCHEDULE_ROUTER_H_

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::model {
struct ModelDescriptor;
}

namespace hrx::loomify_gguf {

struct ScheduleFacts {
  std::string_view platform;
  uint64_t prefill_capacity = 0;
};

// These bindings apply to the architecture product before native linking.
// Returned keys are string literals owned by the rule table.
std::vector<const char *> SelectEarlyScheduleBindings(ScheduleFacts facts);

struct SchedulePlan {
  std::vector<const char *> products;
  std::vector<const char *> early_bindings;
  // Ordered canonical workload keys map back to every contributing layer.
  std::map<std::string, std::vector<uint32_t>> route_layers;
};

// Some platform products supply operations used by particular model families.
std::vector<const char *>
SelectArchitectureProducts(std::string_view family,
                           const std::vector<const char *> &stock_products);

SchedulePlan PlanSchedules(const model::ModelDescriptor &model,
                           ScheduleFacts facts, uint64_t context_capacity,
                           const std::vector<const char *> &stock_products,
                           bool selective_platform_products,
                           const std::vector<uint64_t> &prefill_buckets = {});

} // namespace hrx::loomify_gguf

#endif // HRX_SOLUTIONS_LIB_LOOMIFY_SCHEDULE_ROUTER_H_
