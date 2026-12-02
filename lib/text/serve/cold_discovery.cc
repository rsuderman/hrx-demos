// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/template_analysis.h"
#include "lib/text/serve/discovery_support.h"
#include "lib/text/analysis/selector.h"
#include "lib/jinja/source_template.h"
#include "lib/jinja/analysis.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include "lib/jinja/ast_tools.h"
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
  bool numeric_profile = false;
  std::string numeric_default;
};

// A numeric-map effort macro still advertises only native STRING options.
// Recognize its value flow, then execute both the selector and original source.
// Raw numeric/null/bool admission is a distinct source-only contract.
std::optional<EffortGuard> NumericEffortGuard(const SourceTemplate &unit) {
  const auto name = [](const Expr &e, std::string_view text) {
    return e.kind == Expr::Kind::Name && e.text == text;
  };
  const auto number = [](const Expr &e) -> std::optional<double> {
    if (e.kind != Expr::Kind::Floating && e.kind != Expr::Kind::Integer)
      return std::nullopt;
    double value;
    const auto parsed =
        std::from_chars(e.text.data(), e.text.data() + e.text.size(), value);
    if (parsed.ec != std::errc{} ||
        parsed.ptr != e.text.data() + e.text.size() || !std::isfinite(value))
      return std::nullopt;
    return value;
  };
  const auto test = [&](const Expr &e, std::string_view kind,
                        std::string_view subject) {
    return e.kind == Expr::Kind::Test && e.text == kind && e.args.size() == 1 &&
           name(e.args[0], subject);
  };
  const auto meaningful = [](const std::vector<Node> &nodes) {
    std::vector<Node> result;
    for (const auto &n : nodes)
      if (n.kind != Node::Kind::Text ||
          n.text.find_first_not_of(" \t\r\n") != std::string::npos)
        result.push_back(n);
    return result;
  };
  std::optional<EffortGuard> selected;
  for (const auto &[macro_name, macro] : unit.analysis_macros()) {
    if (!macro->parameters.empty())
      continue;
    const auto body = meaningful(macro->body);
    if (body.size() < 3 || body[0].kind != Node::Kind::Set ||
        body[1].kind != Node::Kind::If || body[2].kind != Node::Kind::If)
      continue;
    const auto &initial = body[0].expression;
    const auto &eff = body[0].text;
    if (initial.kind != Expr::Kind::Conditional || initial.args.size() != 3 ||
        !name(initial.args[1], "reasoning_effort") || !number(initial.args[2]))
      continue;
    const auto &present = initial.args[0];
    if (present.kind != Expr::Kind::Binary || present.text != "and" ||
        present.args.size() != 2 ||
        !test(present.args[0], "defined", "reasoning_effort") ||
        present.args[1].kind != Expr::Kind::Unary ||
        present.args[1].text != "not" || present.args[1].args.size() != 1 ||
        !test(present.args[1].args[0], "none", "reasoning_effort") ||
        !test(body[1].expression, "string", eff))
      continue;
    const auto strings = meaningful(body[1].body),
               numbers = meaningful(body[1].otherwise);
    if (strings.size() != 3 || numbers.size() != 1 ||
        strings[0].kind != Node::Kind::Set ||
        strings[1].kind != Node::Kind::If ||
        strings[2].kind != Node::Kind::Set ||
        numbers[0].kind != Node::Kind::Set)
      continue;
    const auto &key = strings[0].text, &num = strings[2].text;
    const auto &trim = strings[0].expression,
               &membership = strings[1].expression;
    const auto &lookup = strings[2].expression,
               &convert = numbers[0].expression;
    if (trim.kind != Expr::Kind::Filter || trim.text != "trim" ||
        trim.args.size() != 1 || !name(trim.args[0], eff) ||
        membership.kind != Expr::Kind::Binary || membership.text != "not in" ||
        membership.args.size() != 2 || !name(membership.args[0], key) ||
        membership.args[1].kind != Expr::Kind::Name ||
        !Raises(strings[1].body) || !strings[1].otherwise.empty() ||
        lookup.kind != Expr::Kind::GetItem || lookup.args.size() != 2 ||
        !name(lookup.args[0], membership.args[1].text) ||
        !name(lookup.args[1], key) || numbers[0].text != num ||
        convert.kind != Expr::Kind::Filter || convert.text != "float" ||
        convert.args.size() != 1 || !name(convert.args[0], eff))
      continue;
    const auto &range = body[2].expression;
    if (range.kind != Expr::Kind::Binary || range.text != "or" ||
        range.args.size() != 2 || !Raises(body[2].body) ||
        !body[2].otherwise.empty())
      continue;
    const auto &lo = range.args[0], &hi = range.args[1];
    if (lo.kind != Expr::Kind::Binary || lo.text != "<" ||
        lo.args.size() != 2 || !name(lo.args[0], num) ||
        hi.kind != Expr::Kind::Binary || hi.text != ">" ||
        hi.args.size() != 2 || !name(hi.args[0], num) || !number(lo.args[1]) ||
        !number(hi.args[1]))
      continue;
    const Node *map = nullptr;
    const auto &map_name = membership.args[1].text;
    for (const auto &n : unit.ast().body)
      if (n.kind == Node::Kind::Set && n.text == map_name &&
          n.offset < macro->offset)
        map = &n;
    if (!map || map->expression.kind != Expr::Kind::Dict ||
        map->expression.args.empty() || map->expression.args.size() % 2)
      continue;
    bool safe = true;
    size_t writes = 0;
    jinja::VisitSyntax(
        unit.ast().body,
        [&](const Node &n) {
          if (n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture)
            VisitBindingTargets(n, [&](std::string_view target) {
              writes += target == map_name;
            });
          if (n.kind == Node::Kind::For)
            writes += n.text == map_name;
          if (n.kind == Node::Kind::Macro &&
              std::find(n.parameters.begin(), n.parameters.end(), map_name) !=
                  n.parameters.end())
            safe = false;
        },
        [](const Expr &) {});
    safe &= writes == 1;
    const std::set<std::string> locals{
        eff, key, num, map_name, "reasoning_effort", "raise_exception"};
    jinja::VisitSyntax(
        macro->body,
        [&](const Node &n) {
          if (n.kind == Node::Kind::For || n.kind == Node::Kind::Capture ||
              n.kind == Node::Kind::Macro ||
              (n.kind == Node::Kind::Set &&
               (n.text.find('.') != std::string::npos ||
                !locals.count(n.text))))
            safe = false;
        },
        [&](const Expr &e) {
          if ((e.kind == Expr::Kind::Name && !locals.count(e.text)) ||
              (e.kind == Expr::Kind::Call &&
               (e.args.empty() || !name(e.args[0], "raise_exception"))))
            safe = false;
        });
    for (size_t i = 3; i < body.size(); ++i)
      jinja::VisitSyntax(
          std::vector<Node>{body[i]},
          [&](const Node &n) {
            if (n.kind != Node::Kind::Text && n.kind != Node::Kind::Output &&
                n.kind != Node::Kind::If)
              safe = false;
          },
          [&](const Expr &e) {
            if ((e.kind == Expr::Kind::Name && e.text != num) ||
                e.kind == Expr::Kind::Call)
              safe = false;
          });
    if (!safe)
      continue;
    EffortGuard guard;
    guard.offset = macro->offset;
    guard.numeric_profile = true;
    size_t defaults = 0;
    for (size_t i = 0; i < map->expression.args.size(); i += 2) {
      const auto &k = map->expression.args[i], &v = map->expression.args[i + 1];
      const auto value = number(v);
      if (k.kind != Expr::Kind::String || !value ||
          *value < *number(lo.args[1]) || *value > *number(hi.args[1]) ||
          !guard.domain.insert(k.text).second) {
        safe = false;
        break;
      }
      if (*value == *number(initial.args[2])) {
        guard.numeric_default = k.text;
        ++defaults;
      }
    }
    if (!safe || defaults != 1 || selected)
      return std::nullopt;
    guard.selector = {*map, body[0]};
    Node choice = body[1];
    choice.body = {strings[0]};
    Node member = strings[1];
    member.body = {EffortSelection(1)};
    member.otherwise = {EffortSelection(0)};
    choice.body.push_back(std::move(member));
    choice.otherwise = {numbers[0]};
    Node bound = body[2];
    bound.body = {EffortSelection(1)};
    bound.otherwise = {EffortSelection(0)};
    choice.otherwise.push_back(std::move(bound));
    guard.selector.push_back(std::move(choice));
    selected = std::move(guard);
  }
  return selected;
}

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
  auto guards = FindEffortGuards(original.body);
  if (guards.empty())
    if (const auto numeric = NumericEffortGuard(unit))
      guards.push_back(*numeric);
  if (guards.size() != 1)
    return Fail(source, source_name, 0,
                "cold reasoning requires one source-qualified finite literal "
                "effort error guard before history iteration",
                diagnostic);
  const auto &guard = guards.front();
  std::string fallback;
  if (guard.numeric_profile)
    fallback = guard.numeric_default;
  else if (!hrx::jinja::internal::ReadTemplateStringDefault(
               unit, "reasoning_effort", &fallback, diagnostic))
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
            values.emplace_back("null", guard.numeric_profile);
            values.emplace_back("false", guard.numeric_profile);
            if (guard.numeric_profile) {
              values.emplace_back("0.7", true);
              values.emplace_back("true", false);
              values.emplace_back("1.0", false);
            }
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
