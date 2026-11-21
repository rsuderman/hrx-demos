// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/template_analysis.h"
#include "lib/text/serve/discovery_support.h"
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

namespace hrx::text::serve::internal {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
Node EffortSelection(int value) {
  Node result;
  result.kind = Node::Kind::Output;
  result.expression.kind = Expr::Kind::List;
  Expr number;
  number.kind = Expr::Kind::Integer;
  number.text = std::to_string(value);
  result.expression.args.push_back(number);
  number.text = "0";
  result.expression.args.push_back(std::move(number));
  return result;
}

// Retain actual native setup semantics, not an interpreter of their values.
// Ordinary prompt output is irrelevant to the domain selector. Macro output
// remains intact because a setup expression may call the macro.

std::vector<Node> EffortSetup(const std::vector<Node> &nodes) {
  std::vector<Node> result;
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Text || node.kind == Node::Kind::Output)
      continue;
    auto copy = node;
    if (node.kind != Node::Kind::Macro) {
      copy.body = EffortSetup(node.body);
      copy.otherwise = EffortSetup(node.otherwise);
    }
    result.push_back(std::move(copy));
  }
  return result;
}

const std::vector<std::string> &EffortVocabulary() {
  static const std::vector<std::string> values{
      "none", "minimal", "low", "medium", "high", "xhigh", "max"};
  return values;
}

struct EffortNormalization {
  // Empty for an unmodified alias. Facts belong to a binding, so copies made
  // before a rewrite retain their own, potentially different input domain.
  std::string from, to;
};
using EffortAliases = std::map<std::string, EffortNormalization>;

const EffortNormalization *EffortAlias(const Expr &expression,
                                       const EffortAliases &aliases) {
  if (expression.kind == Expr::Kind::Name) {
    const auto found = aliases.find(expression.text);
    return found == aliases.end() ? nullptr : &found->second;
  }
  if (expression.kind == Expr::Kind::Filter &&
      (expression.text == "default" || expression.text == "d") &&
      !expression.args.empty())
    return EffortAlias(expression.args[0], aliases);
  return nullptr;
}

bool EffortRewrite(const Node &node, EffortAliases *aliases) {
  const auto &condition = node.expression;
  if (condition.kind != Expr::Kind::Binary || condition.text != "==" ||
      condition.args.size() != 2 ||
      condition.args[0].kind != Expr::Kind::Name ||
      condition.args[1].kind != Expr::Kind::String)
    return false;
  const auto binding = aliases->find(condition.args[0].text);
  if (binding == aliases->end() || !binding->second.from.empty())
    return false;
  const auto whitespace = [](const Node &part) {
    return part.kind == Node::Kind::Text &&
           part.text.find_first_not_of(" \t\r\n") == std::string::npos;
  };
  for (const auto &part : node.otherwise)
    if (!whitespace(part))
      return false;
  const Node *assignment = nullptr;
  for (const auto &part : node.body) {
    if (whitespace(part))
      continue;
    if (assignment || part.kind != Node::Kind::Set ||
        part.text != binding->first ||
        part.expression.kind != Expr::Kind::String)
      return false;
    assignment = &part;
  }
  if (!assignment)
    return false;
  const auto &vocabulary = EffortVocabulary();
  for (const auto &literal :
       {condition.args[1].text, assignment->expression.text})
    if (std::find(vocabulary.begin(), vocabulary.end(), literal) ==
        vocabulary.end())
      return false;
  binding->second = {condition.args[1].text, assignment->expression.text};
  return true;
}

bool Raises(const std::vector<Node> &body) {
  bool raises = false;
  for (const auto &node : body) {
    if (node.kind == Node::Kind::Text &&
        node.text.find_first_not_of(" \t\r\n") == std::string::npos)
      continue;
    if (node.kind != Node::Kind::Output ||
        node.expression.kind != Expr::Kind::Call ||
        node.expression.args.empty() ||
        node.expression.args[0].kind != Expr::Kind::Name ||
        node.expression.args[0].text != "raise_exception")
      return false;
    raises = true;
  }
  return raises;
}

struct EffortGuard {
  std::set<std::string> domain;
  std::vector<Node> selector;
  size_t offset = 0;
};

void ForgetAssigned(const std::vector<Node> &nodes, EffortAliases *aliases) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Set)
      aliases->erase(node.text);
    if (node.kind != Node::Kind::Macro) {
      ForgetAssigned(node.body, aliases);
      ForgetAssigned(node.otherwise, aliases);
    }
  }
}

// Recognize only the finite literal error-guard shape. Actual source
// conditions, defaults, scopes and membership execute through the existing
// compiler below.
std::vector<EffortGuard> FindEffortGuards(const std::vector<Node> &nodes,
                                          EffortAliases aliases = {
                                              {"reasoning_effort", {}}}) {
  std::vector<EffortGuard> result;
  std::vector<Node> setup;
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Set) {
      const auto *alias = EffortAlias(node.expression, aliases);
      const bool tracked = alias != nullptr;
      const auto normalization = alias ? *alias : EffortNormalization{};
      aliases.erase(node.text);
      if (tracked)
        aliases[node.text] = normalization;
    } else if (node.kind == Node::Kind::If) {
      const auto &condition = node.expression;
      if (condition.kind == Expr::Kind::Binary && condition.text == "not in" &&
          condition.args.size() == 2 &&
          EffortAlias(condition.args[0], aliases) &&
          (condition.args[1].kind == Expr::Kind::Tuple ||
           condition.args[1].kind == Expr::Kind::List) &&
          Raises(node.body)) {
        EffortGuard guard;
        guard.offset = node.offset;
        for (const auto &literal : condition.args[1].args) {
          if (literal.kind != Expr::Kind::String) {
            guard.domain.clear();
            break;
          }
          guard.domain.insert(literal.text);
        }
        const auto &normalization = *EffortAlias(condition.args[0], aliases);
        if (!normalization.from.empty()) {
          // The condition still executes its original literal domain. Publish
          // its preimage under the one proved rewrite, including removed
          // inputs.
          const bool admitted = guard.domain.count(normalization.to);
          guard.domain.erase(normalization.from);
          if (admitted)
            guard.domain.insert(normalization.from);
        }
        if (!guard.domain.empty()) {
          guard.selector = setup;
          Node branch;
          branch.kind = Node::Kind::If;
          branch.expression = condition;
          branch.body.push_back(EffortSelection(1));      // rejected
          branch.otherwise.push_back(EffortSelection(0)); // admitted
          guard.selector.push_back(std::move(branch));
          result.push_back(std::move(guard));
        }
      } else {
        for (bool yes : {true, false}) {
          auto children =
              FindEffortGuards(yes ? node.body : node.otherwise, aliases);
          for (auto &guard : children) {
            Node branch;
            branch.kind = Node::Kind::If;
            branch.expression = condition;
            branch.body = yes ? std::move(guard.selector)
                              : std::vector<Node>{EffortSelection(2)};
            branch.otherwise = yes ? std::vector<Node>{EffortSelection(2)}
                                   : std::move(guard.selector);
            guard.selector = setup;
            guard.selector.push_back(std::move(branch));
            result.push_back(std::move(guard));
          }
        }
      }
      if (!EffortRewrite(node, &aliases)) {
        ForgetAssigned(node.body, &aliases);
        ForgetAssigned(node.otherwise, &aliases);
      }
    } else if (node.kind == Node::Kind::For) {
      // A finite discovery guard inside a history loop needs a scope-specific
      // proof; do not turn one iteration's domain into a global capability.
      ForgetAssigned(node.body, &aliases);
      ForgetAssigned(node.otherwise, &aliases);
    }
    auto retained = EffortSetup({node});
    setup.insert(setup.end(), retained.begin(), retained.end());
  }
  return result;
}

bool QualifyColdReasoning(const SourceTemplate &unit,
                          const GeneratedTemplate &input,
                          const TextFormatAnalysis &format,
                          const GeneratedTemplate &format_selector,
                          const GeneratedTemplate &adaptation,
                          const TextFormatBindings &bindings,
                          const TemplateAnalysisOptions &options,
                          TextReasoningFacts *out, Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  TextReasoningFacts result;
  for (const auto &alternative : format.alternatives)
    result.enabled |= !alternative.reasoning_open.empty();
  if (!result.enabled ||
      std::find(input.external_bindings.begin(), input.external_bindings.end(),
                "reasoning_effort") == input.external_bindings.end()) {
    *out = result;
    return true;
  }
  const auto &original = unit.ast();
  const auto guards = FindEffortGuards(original.body);
  if (guards.size() != 1)
    return Fail(source, source_name, 0,
                "cold reasoning requires one source-qualified finite literal "
                "effort error guard before history iteration",
                diagnostic);
  const auto &guard = guards.front();
  std::string fallback;
  if (!hrx::jinja::internal::ReadTemplateStringDefault(unit, "reasoning_effort",
                                                       &fallback, diagnostic))
    return false;
  const auto &vocabulary = EffortVocabulary();
  for (const auto &value : guard.domain) {
    const auto found = std::find(vocabulary.begin(), vocabulary.end(), value);
    if (found == vocabulary.end())
      return Fail(source, source_name, guard.offset,
                  "source reasoning effort is outside native discovery "
                  "vocabulary: " +
                      value,
                  diagnostic);
    result.effort_mask |= int64_t{1} << (found - vocabulary.begin());
  }
  const auto default_value =
      std::find(vocabulary.begin(), vocabulary.end(), fallback);
  if (!guard.domain.count(fallback) || default_value == vocabulary.end() ||
      (result.effort_mask & ~int64_t{1}) == 0)
    return Fail(source, source_name, guard.offset,
                "source reasoning effort default/domain cannot be advertised "
                "by native discovery",
                diagnostic);
  result.default_effort = default_value - vocabulary.begin();
  Template selector_ast;
  selector_ast.body = guard.selector;
  GeneratedTemplate generated;
  if (!CompileTemplateSelector(source, source_name, selector_ast, &generated,
                               diagnostic))
    return false;
  std::unique_ptr<PreparedTemplate> renderer, selector, adaptation_selector;
  std::string error;
  for (const auto &[generated, prepared] :
       std::vector<std::pair<const GeneratedTemplate *,
                             std::unique_ptr<PreparedTemplate> *>>{
           {&input, &renderer},
           {&format_selector, &selector},
           {&adaptation, &adaptation_selector}})
    if (!PreparedTemplate::Prepare(
            *generated, options.helper_root, options.scratch_parent,
            options.bytecode, prepared, &error, nullptr,
            options.resources_unavailable, options.internal_error))
      return Fail(source, source_name, 0,
                  "cannot prepare compiled template analysis: " + error,
                  diagnostic);

  std::unique_ptr<PreparedTemplate> effort_selector;
  if (!PreparedTemplate::Prepare(
          generated, options.helper_root, options.scratch_parent,
          options.bytecode, &effort_selector, &error, nullptr,
          options.resources_unavailable, options.internal_error))
    return Fail(source, source_name, guard.offset,
                "cannot prepare source effort guard: " + error, diagnostic);
  bool found = false;
  const auto ColdFailure = [&](std::string_view text, std::string_view name,
                               size_t offset, const std::string &message,
                               Diagnostic *out_diagnostic) {
    Fail(text, name, offset, message, out_diagnostic);
    return InputVisit::Fail;
  };
  if (!VisitTemplateInputs(
          original, input, format, bindings,
          [&](const TemplateInput &candidate) {
            std::vector<ProbeMessage> normalized;
            if (!Normalize(candidate.environment, candidate.history, format,
                           *adaptation_selector, &normalized, &error))
              return InputVisit::Continue;
            Object context = candidate.environment;
            context["messages"] = Messages(normalized);
            std::string prompt;
            if (!renderer->Render(Json(context), &prompt, &error))
              return InputVisit::Continue;
            int64_t format_id = -1, startup = -1;
            if (!selector->SelectFormat(Json(context), &format_id, &startup,
                                        &error))
              return InputVisit::Continue;
            if (format_id < 0 ||
                static_cast<size_t>(format_id) >= format.alternatives.size() ||
                startup < 0 || startup > 2)
              return ColdFailure(
                  source, source_name, 0,
                  "compiled selector returned an invalid format/startup",
                  diagnostic);
            if (format.alternatives[format_id].reasoning_open.empty())
              return InputVisit::Continue;
            context.erase("reasoning_effort");
            int64_t admission = -1, zero = -1;
            if (!effort_selector->SelectFormat(Json(context), &admission, &zero,
                                               &error))
              return ColdFailure(source, source_name, guard.offset,
                                 "cannot execute source effort guard: " + error,
                                 diagnostic);
            if (admission == 2 && zero == 0)
              return InputVisit::Continue; // Inactive guards establish no
                                           // domain.
            if (admission != 0 || zero != 0)
              return ColdFailure(
                  source, source_name, guard.offset,
                  "source effort default is rejected in active context",
                  diagnostic);
            std::vector<std::pair<std::string, bool>> values{{kMissing, true}};
            for (const auto &value : vocabulary)
              values.emplace_back(Quote(value), guard.domain.count(value));
            values.emplace_back("null", false);
            values.emplace_back("false", false);
            values.emplace_back(Quote("PROBE_UNKNOWN_EFFORT"), false);
            for (const auto &[value, expected] : values) {
              context["reasoning_effort"] = value;
              const auto json = Json(context);
              std::string rendered;
              const bool accepted = renderer->Render(json, &rendered, &error);
              if (!effort_selector->SelectFormat(json, &admission, &zero,
                                                 &error) ||
                  zero != 0 || admission != (expected ? 0 : 1) ||
                  accepted != expected)
                return ColdFailure(
                    source, source_name, guard.offset,
                    "compiled source reasoning effort admission disagrees "
                    "with its finite discovery domain for " +
                        value + ": " + error,
                    diagnostic);
            }
            found = true;
            return InputVisit::Stop;
          }))
    return false;
  if (found) {
    *out = result;
    return true;
  }
  return Fail(source, source_name, guard.offset,
              "no source-valid reasoning context activates the effort guard",
              diagnostic);
}

} // namespace hrx::text::serve::internal
