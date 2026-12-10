// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_NATIVE_TEMPLATE_RUNNER_H_
#define HRX_SOLUTIONS_LIB_JINJA_NATIVE_TEMPLATE_RUNNER_H_

#include "lib/jinja/compiler.h"
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

typedef struct iree_tokenizer_t iree_tokenizer_t;

namespace hrx::jinja {

// An owned CPU entrypoint of a compiled template. Callers supply declared
// helper resources. Native compiler/runtime objects remain private.
class PreparedTemplate {
public:
  ~PreparedTemplate();
  PreparedTemplate(const PreparedTemplate &) = delete;
  PreparedTemplate &operator=(const PreparedTemplate &) = delete;

  // Prepare once through strict native LINK and SOURCE or bytecode loading.
  // Helpers must be relative resource paths without traversal. Preparation is
  // in memory. The scratch argument is accepted for existing callers. Failure
  // preserves *out. Helper files are linked as primary inputs.
  // An optional native tokenizer supplies the existing input module's encoding
  // capabilities. It is borrowed and must outlive the returned instance.
  static bool Prepare(const GeneratedTemplate &generated,
                      const std::string &helper_root,
                      const std::string &scratch_parent, bool bytecode,
                      std::unique_ptr<PreparedTemplate> *out,
                      std::string *error,
                      const iree_tokenizer_t *tokenizer = nullptr,
                      bool *resources_unavailable = nullptr,
                      bool *internal_error = nullptr);

  // Prepares all entrypoints of a combined compiler product in one VM program.
  // Helpers are libraries, so cross-module references require public symbols.
  // The result contains one owning entrypoint handle per name, in the same
  // order. Calls through sibling handles serialize around their shared VM
  // invocation. Failure preserves *out. Helper paths and the borrowed tokenizer
  // follow the same contract as Prepare.
  static bool PrepareBatch(const GeneratedTemplate &combined,
                           const std::vector<std::string> &entrypoints,
                           const std::string &helper_root, bool bytecode,
                           std::vector<std::unique_ptr<PreparedTemplate>> *out,
                           std::string *error,
                           const iree_tokenizer_t *tokenizer = nullptr,
                           bool *resources_unavailable = nullptr,
                           bool *internal_error = nullptr);

  // Invokes the same prepared program. Copies result bytes before releasing VM
  // variants, including when the return aliases an argument. Failure preserves
  // *out and does not prevent a subsequent render.
  // When requested, native_status_code receives the actual native status code
  // (zero on success); diagnostics consumers need not guess its classification
  // from message text. This does not expose native handles or status ownership.
  bool Render(std::string_view environment_json, std::string *out,
              std::string *error, int32_t *native_status_code = nullptr);

  // Invokes a prepared generated selector with its two-scalar result ABI.
  // Failure preserves both outputs; no private scanner state is interpreted.
  bool SelectFormat(std::string_view environment_json, int64_t *format_id,
                    int64_t *startup_mode, std::string *error);

  // Internal adaptation entrypoint: original values and native ordinals, with
  // Undefined call/call_index when has_call is false. Failure preserves
  // outputs.
  bool SelectAdaptation(std::string_view environment_json,
                        std::string_view message_json, int64_t message_index,
                        std::string_view call_json, int64_t call_index,
                        bool has_call, int64_t *mask, int64_t *mode,
                        std::string *error);

private:
  struct Impl;
  static bool PrepareRoots(const GeneratedTemplate &,
                           const std::vector<std::string> &entrypoints,
                           const std::string &helper_root, bool bytecode,
                           bool library_helpers,
                           std::vector<std::unique_ptr<PreparedTemplate>> *out,
                           std::string *error, const iree_tokenizer_t *,
                           bool *resources_unavailable, bool *internal_error);
  PreparedTemplate(std::shared_ptr<Impl> impl, size_t entry);
  std::shared_ptr<Impl> impl_;
  size_t entry_;
};

} // namespace hrx::jinja

#endif // HRX_SOLUTIONS_LIB_JINJA_NATIVE_TEMPLATE_RUNNER_H_
