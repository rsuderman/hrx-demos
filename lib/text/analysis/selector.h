// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_ANALYSIS_SELECTOR_H_
#define HRX_SOLUTIONS_LIB_TEXT_ANALYSIS_SELECTOR_H_

#include "lib/jinja/ast.h"
#include "lib/jinja/compiler.h"
#include "lib/jinja/diagnostic.h"
#include <string_view>

namespace hrx::text::analysis {

struct TextFormatAnalysis;

enum class TemplateSelectorKind { Format, Adaptation };

// Lowers an analyzer-owned request-only AST slice using the language compiler's
// expressions, macros and namespace semantics. Each returning path must emit
// exactly one [format_id, startup_mode] pair of nonnegative integer literals;
// startup_mode is CONTENT=0, REASONING_OPEN=1 or REASONING_MAY_OPEN=2. An
// adaptation selector instead returns [adaptation_route, 0]. Loops may compute
// dependencies but cannot emit a selection. Macro output remains ordinary
// source computation. Format entrypoints take one environment buffer;
// adaptation entrypoints require worker names and take
// base/message/index/call/index/presence. Both return two i64 values. Failure
// preserves *out.
bool CompileTemplateSelector(
    std::string_view original_source, std::string_view source_name,
    const jinja::Template &selector_slice, jinja::GeneratedTemplate *out,
    jinja::Diagnostic *diagnostic,
    TemplateSelectorKind kind = TemplateSelectorKind::Format,
    const jinja::AdaptationWorkerBindings *workers = nullptr);

// Adaptation uses the analyzer's four protected names and six direct operands.
// Format selectors retain their one-environment entrypoint.
bool CompileAdaptationSelector(std::string_view original_source,
                               std::string_view source_name,
                               const TextFormatAnalysis &analysis,
                               jinja::GeneratedTemplate *out,
                               jinja::Diagnostic *diagnostic);

} // namespace hrx::text::analysis
#endif // HRX_SOLUTIONS_LIB_TEXT_ANALYSIS_SELECTOR_H_
