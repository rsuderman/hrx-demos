// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_DISCOVERY_SUPPORT_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_DISCOVERY_SUPPORT_H_
#include "lib/text/serve/template_analysis.h"
#include "lib/jinja/native/template_runner.h"
#include <functional>
#include <map>
#include <vector>
namespace hrx::text::serve::internal {
using Object = std::map<std::string, std::string>;
inline constexpr char kMissing[] = "\001undefined";
std::string Quote(std::string_view text);
std::string Json(const Object &object);
std::string Array(const std::vector<std::string> &values);
bool Fail(std::string_view source, std::string_view source_name, size_t offset,
          const std::string &message, jinja::Diagnostic *diagnostic);
size_t Offset(const analysis::TextFormatAlternative &format);

struct ProbeCall {
  std::string name;
  std::string id;
  Object arguments;
  bool mapped = false;
  std::string Serialize(bool wire = false) const;
};
struct ProbeMessage {
  std::string role;
  std::string content;
  std::string reasoning;
  std::string call_id;
  std::vector<ProbeCall> calls;
  std::string Serialize(bool wire = false) const;
};
std::string Messages(const std::vector<ProbeMessage> &messages,
                     bool wire = false);
ProbeMessage Message(std::string role, std::string_view content);
bool Normalize(const Object &base, const std::vector<ProbeMessage> &original,
               const analysis::TextFormatAnalysis &analysis,
               jinja::PreparedTemplate &adaptation_selector,
               std::vector<ProbeMessage> *normalized, std::string *error);

enum class InputVisit { Continue, Stop, Fail };
// Borrowed only for this synchronous callback; no environment/history escapes.
struct TemplateInput {
  const Object &environment;
  const std::vector<ProbeMessage> &history;
  size_t candidate_index;
  bool route_candidate;
  int history_kind;
  int tools_kind;
};
bool VisitTemplateInputs(
    const jinja::Template &original, const jinja::GeneratedTemplate &input,
    const analysis::TextFormatAnalysis &analysis,
    const analysis::TextFormatBindings &bindings,
    const std::function<InputVisit(const TemplateInput &)> &visit);

bool QualifyColdReasoning(
    const jinja::SourceTemplate &, const jinja::GeneratedTemplate &,
    const analysis::TextFormatAnalysis &, const jinja::GeneratedTemplate &,
    const jinja::GeneratedTemplate &, const analysis::TextFormatBindings &,
    const TemplateAnalysisOptions &, TextReasoningFacts *, jinja::Diagnostic *);
} // namespace hrx::text::serve::internal
#endif
