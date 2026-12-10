// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/template_analysis.h"
#include "lib/text/serve/discovery_support.h"
#include "lib/text/serve/native_bindings.h"
#include "lib/text/serve/pattern_lowering.h"
#include "lib/text/analysis/selector.h"
#include "lib/jinja/source_template.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace hrx::text::serve {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace internal;
bool CompileAdaptationSelector(std::string_view source, std::string_view name,
                               const TextFormatAnalysis &analysis,
                               GeneratedTemplate *out, Diagnostic *diagnostic) {
  const auto workers =
      AdaptationInputs({analysis.adaptation_message_binding,
                        analysis.adaptation_message_index_binding,
                        analysis.adaptation_call_binding,
                        analysis.adaptation_call_index_binding});
  if (analysis.compact_adaptation) {
    const auto &program = *analysis.compact_adaptation;
    const jinja::DecisionProgram table{
        program.prelude,
        {program.predicates.begin(), program.predicates.end()},
        {program.selections.begin(), program.selections.end()}};
    return jinja::internal::CompileTemplateDecisionTable(
        source, name, table, "jinja.select_adaptation", "jinja.adaptation.",
        workers, out, diagnostic);
  }
  return CompileTemplateSelector(
      source, name, analysis.adaptation_selector_template, out, diagnostic,
      TemplateSelectorKind::Adaptation, &workers);
}

bool internal::AnalyzeTemplate(const SourceTemplate &unit,
                               const GeneratedTemplate &input,
                               const TextFormatBindings &bindings,
                               const TemplateAnalysisOptions &options,
                               AnalyzedTemplate *out, Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  if (!out)
    return Fail(source, source_name, 0, "analysis output must not be null",
                diagnostic);
  AnalyzedTemplate result;
  result.renderer = input;
  if (!analysis::internal::AnalyzeTextFormat(unit, bindings, &result.format,
                                             diagnostic) ||
      !CompileTemplateSelector(source, source_name,
                               result.format.selector_template,
                               &result.selector, diagnostic) ||
      !CompileAdaptationSelector(source, source_name, result.format,
                                 &result.adaptation_selector, diagnostic))
    return false;
  if (result.format.alternatives.empty())
    return Fail(source, source_name, 0,
                "format analysis returned no executable alternatives",
                diagnostic);
  if (!QualifyColdReasoning(unit, input, result.format, result.selector,
                            result.adaptation_selector, bindings, options,
                            &result.reasoning, diagnostic))
    return false;
  TextUserContinuation continuation;
  if (analysis::internal::AnalyzeUserContinuation(
          unit, bindings, result.format, &continuation,
          &result.continuation_diagnostic)) {
    RecipeBuilder builder(result.format, source);
    Template recipe;
    std::string continuation_error;
    UserContinuationProduct product;
    if (!builder.BuildContinuation(continuation, &recipe,
                                   &continuation_error)) {
      Fail(source, source_name, 0,
           "cannot materialize continued USER recipe: " + continuation_error,
           &result.continuation_diagnostic);
    } else if (CompileTemplateRenderer(source, source_name, recipe,
                                       &product.renderer,
                                       &result.continuation_diagnostic)) {
      bool available = true;
      for (const auto &name : product.renderer.external_bindings)
        if (name != continuation.text_binding &&
            !bindings.strings.count(name)) {
          Fail(source, source_name, 0,
               "continued USER recipe retains unavailable binding: " + name,
               &result.continuation_diagnostic);
          available = false;
          break;
        }
      if (available) {
        product.text_binding = continuation.text_binding;
        product.assistant_closure = continuation.assistant_closure;
        result.continuation = std::move(product);
      }
    }
  }
  *out = std::move(result);
  if (diagnostic)
    *diagnostic = {};
  return true;
}

bool AnalyzeTemplate(std::string_view source, std::string_view source_name,
                     const GeneratedTemplate &input,
                     const TextFormatBindings &bindings,
                     const TemplateAnalysisOptions &options,
                     AnalyzedTemplate *out, Diagnostic *diagnostic) {
  if (!out)
    return Fail(source, source_name, 0, "analysis output must not be null",
                diagnostic);
  std::unique_ptr<SourceTemplate> unit;
  return SourceTemplate::Parse(source, source_name, &unit, diagnostic) &&
         internal::AnalyzeTemplate(*unit, input, bindings, options, out,
                                   diagnostic);
}

} // namespace hrx::text::serve
