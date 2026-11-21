// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_TESTING_TEMPLATE_QUALIFICATION_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_TESTING_TEMPLATE_QUALIFICATION_H_
#include "lib/text/serve/template_analysis.h"
#include "lib/jinja/native/template_runner.h"

namespace hrx::text::serve {
struct TemplateQualification {
  size_t validated_probe_count = 0;
};
// Already qualified programs for sequential follow-on checks of the same exact
// analysis and form. Ownership is local to the caller; no cross-test cache
// exists.
struct QualifiedTemplatePrograms {
  std::unique_ptr<jinja::PreparedTemplate> renderer;
  std::unique_ptr<jinja::PreparedTemplate> selector;
};
// Development-only differential qualification of exact production products.
// Failure preserves the report and optional programs. On success, optional
// programs receive ownership of the renderer/selector used by qualification;
// omitting the output destroys all prepared programs before returning. No
// package product is changed.
bool QualifyTemplate(std::string_view source, std::string_view source_name,
                     const analysis::TextFormatBindings &bindings,
                     const AnalyzedTemplate &analyzed,
                     const TemplateAnalysisOptions &options,
                     TemplateQualification *out, jinja::Diagnostic *diagnostic,
                     QualifiedTemplatePrograms *programs = nullptr);
} // namespace hrx::text::serve
#endif
