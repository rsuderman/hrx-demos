// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_TESTING_TEMPLATE_QUALIFICATION_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_TESTING_TEMPLATE_QUALIFICATION_H_
#include "lib/text/serve/template_analysis.h"

namespace hrx::text::serve {
struct TemplateQualification {
  size_t validated_probe_count = 0;
};
// Development-only differential qualification of exact production products.
// Failure leaves the caller's report unchanged; no package product is changed.
bool QualifyTemplate(std::string_view source, std::string_view source_name,
                     const analysis::TextFormatBindings &bindings,
                     const AnalyzedTemplate &analyzed,
                     const TemplateAnalysisOptions &options,
                     TemplateQualification *out, jinja::Diagnostic *diagnostic);
} // namespace hrx::text::serve
#endif
