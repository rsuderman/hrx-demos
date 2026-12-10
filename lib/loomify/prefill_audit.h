// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOMIFY_PREFILL_AUDIT_H_
#define LOOMIFY_PREFILL_AUDIT_H_
#include "loomc/module.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
namespace hrx::loomify_gguf {
// Capacity is static configured geometry, never an observed active token count.
struct PrefillAuditRoot {
  std::string symbol;
  std::optional<int64_t> logical_rows;
  // Populated by the audit, ignored on input.
  size_t visits = 0;
  std::string inspection, capacity_source;
};
struct PrefillAuditPolicy {
  int64_t threshold = 17;
  size_t max_visits = 20000;
  size_t max_records = 64;
};
struct PrefillAuditRecord {
  std::string root, path, callee, operation_class, classification;
  std::optional<int64_t> root_capacity, launch_rows, runtime_active_rows, k, n;
  bool dynamic_branch = false;
};
struct PrefillAuditReport {
  std::vector<PrefillAuditRoot> roots;
  std::vector<PrefillAuditRecord> findings, exemptions, unresolved;
  size_t visits = 0, unclassified_launches = 0;
  size_t finding_count = 0, exemption_count = 0, unresolved_count = 0;
  bool records_truncated = false;
  int64_t threshold = 17;
  // A policy verdict about potential routes; this is not runtime observation.
  std::string verdict() const;
};
// An empty root list discovers public commands. Only verified ordinary execute
// wrappers or the ordinary embedding ABI establish logical capacity; custom
// roots without a supported capacity proof remain uninspected.
// Requires exclusive module access while verification caches are populated;
// the audit borrows verified IR without cloning or rewriting the program.
bool AuditPrefill(const loomc_module_t *module,
                  const std::vector<PrefillAuditRoot> &roots,
                  const PrefillAuditPolicy &policy, PrefillAuditReport *report,
                  std::string *error);
// Bounded independently of symbol/path lengths; omitted records are counted.
std::string PrefillAuditJson(const PrefillAuditReport &report);
} // namespace hrx::loomify_gguf
#endif
