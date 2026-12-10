// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_TEMPLATE_ANALYSIS_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_TEMPLATE_ANALYSIS_H_

#include "lib/text/analysis/format_analysis.h"
#include "lib/jinja/compiler.h"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::text::serve {

struct TemplateAnalysisOptions {
  std::string helper_root;
  std::string scratch_parent; // Accepted for existing callers.
  bool bytecode = false;
  bool *resources_unavailable = nullptr;
  bool *internal_error = nullptr;
};

// Cold native discovery facts, not request-option admission rules. Effort bits
// and the default use the existing none/minimal/low/medium/high/xhigh/max ABI.
struct TextReasoningFacts {
  bool enabled = false;
  int64_t effort_mask = 0;
  int64_t default_effort = 0;
};

struct UserContinuationProduct {
  jinja::GeneratedTemplate renderer;
  std::string text_binding;
  std::string assistant_closure;
};

// Fixed native turn hooks cannot receive arbitrary original request kwargs.
// These source-derived names must be absent at request admission; their normal
// Undefined evaluation (including source errors) is preserved by the hooks.
struct TextTurnControls {
  jinja::GeneratedTemplate renderer;
  std::vector<std::string> omitted_request_bindings;
};

// Owned generation inputs. No prepared VM, borrowed source view or temporary
// probe storage survives this result. Package construction consumes these exact
// products rather than deriving text behavior a second time.
struct AnalyzedTemplate {
  analysis::TextFormatAnalysis format;
  jinja::GeneratedTemplate renderer;
  jinja::GeneratedTemplate selector;
  jinja::GeneratedTemplate adaptation_selector;
  TextReasoningFacts reasoning;
  // An unavailable bounded USER shortcut does not invalidate structured chat.
  // The diagnostic retains the exact source limitation for shortcut rejection.
  std::optional<UserContinuationProduct> continuation;
  jinja::Diagnostic continuation_diagnostic;
};

// Lowers the analyzed request adaptation into the fixed Serve worker ABI.
bool CompileAdaptationSelector(std::string_view original_source,
                               std::string_view source_name,
                               const analysis::TextFormatAnalysis &analysis,
                               jinja::GeneratedTemplate *out,
                               jinja::Diagnostic *diagnostic);

// Constructs the source-derived selectors, cold reasoning facts and actual USER
// product. Native execution is needed only for finite effort discovery,
// stopping on its first active context. Broad differential qualification is
// test-only. An unavailable USER shortcut preserves structured chat. Failure
// leaves *out unchanged; no VM or temporary context survives the owned result.
bool AnalyzeTemplate(std::string_view source, std::string_view source_name,
                     const jinja::GeneratedTemplate &input,
                     const analysis::TextFormatBindings &bindings,
                     const TemplateAnalysisOptions &options,
                     AnalyzedTemplate *out, jinja::Diagnostic *diagnostic);

// Lowers source-owned assistant/call recipes to the fixed a401 completion and
// formatter hooks. This fragment does not compose selectors or request
// adapters. Request adapters must reject provided omitted_request_bindings.
// Unavailable native/history/compiler context remains a source diagnostic.
bool EmitTextTurnControls(std::string_view source, std::string_view source_name,
                          const analysis::TextFormatAnalysis &analysis,
                          const analysis::TextFormatBindings &bindings,
                          TextTurnControls *out, jinja::Diagnostic *diagnostic,
                          bool allow_terminal_reuse = true);

namespace internal {
bool EmitTextTurnControls(const jinja::SourceTemplate &source,
                          const jinja::GeneratedTemplate &input,
                          const analysis::TextFormatAnalysis &analysis,
                          const analysis::TextFormatBindings &bindings,
                          TextTurnControls *out, jinja::Diagnostic *diagnostic,
                          bool allow_terminal_reuse = true);
// Package preparation shares the original source owner across all consumers.
// Returned products remain independent of that owner's lifetime.
bool AnalyzeTemplate(const jinja::SourceTemplate &source,
                     const jinja::GeneratedTemplate &input,
                     const analysis::TextFormatBindings &bindings,
                     const TemplateAnalysisOptions &options,
                     AnalyzedTemplate *out, jinja::Diagnostic *diagnostic);
} // namespace internal

} // namespace hrx::text::serve

#endif // HRX_SOLUTIONS_LIB_TEXT_SERVE_TEMPLATE_ANALYSIS_H_
