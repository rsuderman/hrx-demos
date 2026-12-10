// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_LINKING_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_LINKING_H_
#include "loomc/module.h"
#include "lib/loom/native_linking.h"
#include <memory>
#include <string>
#include <vector>
namespace hrx::loomify_gguf {
struct ArchitectureFiles;
struct PlatformProfile;
struct SchedulePlan;
// The common numerical composition path. Platform operation products are
// required BUILD-owned inputs, selected before native materialization.
bool LinkNumericalProducts(loomc_context_t *, loomc_workspace_t *,
                           const std::string &library_root,
                           const std::string &configuration,
                           const ArchitectureFiles &, const PlatformProfile &,
                           loomc_module_t **out, std::string *error,
                           bool retain_source_identity = false,
                           bool *resources_unavailable = nullptr,
                           bool *internal_error = nullptr,
                           const hrx::loom::LateConfiguration &late = {},
                           uint64_t prefill_capacity = 0);
bool LinkNumericalProducts(
    loomc_context_t *context, loomc_workspace_t *workspace,
    const std::string &library_root, const std::string &configuration,
    const ArchitectureFiles &architecture, const PlatformProfile &platform,
    loomc_module_t **out, std::string *error, bool retain_source_identity,
    bool *resources_unavailable, bool *internal_error,
    const hrx::loom::LateConfiguration &late, uint64_t prefill_capacity,
    const SchedulePlan *schedule);
// Loomify composition policy over the shared strict LINK operation. Numerical
// normalization, when requested, precedes concrete-root validation. Only the
// selected products are read. Returns one owning result; failure preserves
// *out.
bool LinkConfiguredProducts(loomc_context_t *, loomc_workspace_t *,
                            const std::string &configuration,
                            const std::vector<std::string> &product_paths,
                            const std::vector<const char *> &roots,
                            bool normalize_numerical, loomc_module_t **out,
                            std::string *error,
                            bool *resources_unavailable = nullptr,
                            bool *internal_error = nullptr,
                            const hrx::loom::LateConfiguration &late = {},
                            loomc_module_t *first_product = nullptr);
// Reuse immutable numerical inputs for a series of same-target materialization
// cases. Prepare providers before linking so setup failures cannot satisfy a
// caller's expected case rejection. Each case gets its own temporary workspace.
class PreparedNumericalLinker {
public:
  static std::unique_ptr<PreparedNumericalLinker>
  Create(loomc_target_environment_t *environment, std::string *error);
  ~PreparedNumericalLinker();

  bool Prepare(const std::vector<std::string> &product_paths,
               std::string *error);
  bool Link(const std::string &configuration,
            const std::vector<std::string> &product_paths,
            const std::vector<const char *> &roots, loomc_module_t **out,
            std::string *error, bool *internal_error = nullptr);

private:
  struct State;
  explicit PreparedNumericalLinker(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

} // namespace hrx::loomify_gguf
#endif
