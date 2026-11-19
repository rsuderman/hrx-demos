// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/discovery_support.h"
#include "lib/jinja/emission.h"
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
using hrx::jinja::internal::BindDefaultFilter;
using hrx::jinja::internal::DefaultFilterArguments;
using hrx::jinja::internal::QuoteJsonString;
using Assignment = std::map<std::vector<std::string>, std::string>;
std::string Quote(std::string_view text) { return QuoteJsonString(text); }

std::string Json(const Object &object) {
  std::string result = "{";
  bool first = true;
  for (const auto &[key, value] : object) {
    if (value == kMissing)
      continue;
    if (!first)
      result += ',';
    first = false;
    result += Quote(key) + ':' + value;
  }
  return result + '}';
}

std::string Array(const std::vector<std::string> &values) {
  std::string result = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i)
      result += ',';
    result += values[i];
  }
  return result + ']';
}

struct BindingTree {
  std::string value;
  std::map<std::string, BindingTree> children;
  std::string Serialize() const {
    if (children.empty())
      return value;
    Object fields;
    for (const auto &[key, child] : children)
      fields[key] = child.Serialize();
    return Json(fields);
  }
};

void Apply(const Assignment &assignment, Object *environment) {
  std::map<std::string, BindingTree> roots;
  for (const auto &[path, value] : assignment) {
    if (path.empty())
      continue;
    BindingTree *node = &roots[path.front()];
    for (size_t i = 1; i < path.size(); ++i)
      node = &node->children[path[i]];
    node->value = value;
  }
  for (const auto &[key, root] : roots) {
    if (root.value == kMissing && root.children.empty())
      environment->erase(key);
    else
      (*environment)[key] = root.Serialize();
  }
}

bool Path(const Expr &expression, std::vector<std::string> *out) {
  if (expression.kind == Expr::Kind::Name) {
    out->push_back(expression.text);
    return true;
  }
  if (expression.kind == Expr::Kind::Call && expression.args.size() >= 2 &&
      expression.args[0].kind == Expr::Kind::GetAttr &&
      expression.args[0].text == "get" && !expression.args[0].args.empty() &&
      expression.args[1].kind == Expr::Kind::String &&
      Path(expression.args[0].args[0], out)) {
    out->push_back(expression.args[1].text);
    return true;
  }
  if ((expression.kind == Expr::Kind::GetAttr ||
       expression.kind == Expr::Kind::GetItem) &&
      !expression.args.empty()) {
    if (!Path(expression.args[0], out))
      return false;
    if (expression.kind == Expr::Kind::GetAttr) {
      out->push_back(expression.text);
      return true;
    }
    if (expression.args.size() == 2 &&
        expression.args[1].kind == Expr::Kind::String) {
      out->push_back(expression.args[1].text);
      return true;
    }
  }
  out->clear();
  return false;
}

bool Literal(const Expr &expression, std::string *out) {
  switch (expression.kind) {
  case Expr::Kind::String:
    *out = Quote(expression.text);
    return true;
  case Expr::Kind::Integer:
    *out = expression.text;
    return true;
  case Expr::Kind::Boolean:
    *out = expression.text;
    return true;
  case Expr::Kind::None:
    *out = "null";
    return true;
  default:
    return false;
  }
}

bool Merge(const Assignment &a, const Assignment &b, Assignment *out) {
  *out = a;
  for (const auto &[path, value] : b) {
    const auto found = out->find(path);
    if (found != out->end() && found->second != value)
      return false;
    (*out)[path] = value;
  }
  return true;
}

void Deduplicate(std::vector<Assignment> *assignments) {
  std::set<Assignment> seen;
  const auto end = std::remove_if(
      assignments->begin(), assignments->end(),
      [&](const Assignment &value) { return !seen.insert(value).second; });
  assignments->erase(end, assignments->end());
}

using ResolveProbePath = std::function<bool(std::vector<std::string> *path)>;
using ProbeSuggestion = std::function<bool(const Assignment &)>;

bool Suggest(std::vector<std::string> path, std::string value,
             const Assignment &prefix, const ResolveProbePath &resolve,
             const ProbeSuggestion &consume) {
  // Local/snapshot conditions cannot be set through request kwargs. Their
  // actual value is established by native execution of the selector slice.
  if (!resolve(&path))
    return consume(prefix);
  Assignment result;
  return Merge(prefix, Assignment{{std::move(path), std::move(value)}}, &result)
             ? consume(result)
             : false;
}

// Construct finite input suggestions from supported guard syntax. This is not a
// condition evaluator: namespace/local expressions may yield no suggestion,
// and only actual native execution can establish a route. Missing coverage is
// reported instead of treating an unconstructed condition as false.
bool VisitGuardCandidates(const Expr &expression, bool truth,
                          const Assignment &prefix,
                          const ResolveProbePath &resolve,
                          const ProbeSuggestion &consume) {
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1)
    return VisitGuardCandidates(expression.args[0], !truth, prefix, resolve,
                                consume);
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2) {
    const bool and_operator = expression.text == "and";
    const bool or_operator = expression.text == "or";
    if (and_operator || or_operator) {
      if ((and_operator && truth) || (or_operator && !truth))
        return VisitGuardCandidates(expression.args[0], truth, prefix, resolve,
                                    [&](const Assignment &left) {
                                      return VisitGuardCandidates(
                                          expression.args[1], truth, left,
                                          resolve, consume);
                                    });
      return VisitGuardCandidates(expression.args[0], truth, prefix, resolve,
                                  consume) ||
             VisitGuardCandidates(expression.args[1], truth, prefix, resolve,
                                  consume);
    }
    if (expression.text == "==" || expression.text == "!=") {
      std::vector<std::string> path;
      std::string value;
      bool known = Path(expression.args[0], &path) &&
                   Literal(expression.args[1], &value);
      if (!known) {
        path.clear();
        known = Path(expression.args[1], &path) &&
                Literal(expression.args[0], &value);
      }
      if (known) {
        if (truth == (expression.text == "!="))
          value = value == "false" ? "true" : "false";
        return Suggest(std::move(path), std::move(value), prefix, resolve,
                       consume);
      }
    }
  }
  if (expression.kind == Expr::Kind::Test && !expression.args.empty()) {
    std::vector<std::string> path;
    if (Path(expression.args.front(), &path)) {
      std::string value;
      if (expression.text == "defined")
        value = truth ? "true" : kMissing;
      else if (expression.text == "undefined")
        value = truth ? kMissing : "true";
      else if (expression.text == "none")
        value = truth ? "null" : "true";
      else if (expression.text == "string")
        value = truth ? Quote("PROBE_BINDING") : "{}";
      else if (expression.text == "mapping")
        value = truth ? "{}" : Quote("PROBE_BINDING");
      if (!value.empty())
        return Suggest(std::move(path), std::move(value), prefix, resolve,
                       consume);
    }
  }
  if (expression.kind == Expr::Kind::Filter &&
      (expression.text == "default" || expression.text == "d") &&
      !expression.args.empty())
    return VisitGuardCandidates(expression.args.front(), truth, prefix, resolve,
                                consume);
  std::vector<std::string> path;
  if (Path(expression, &path))
    return Suggest(std::move(path), truth ? "true" : "false", prefix, resolve,
                   consume);
  return consume(prefix);
}

void CollectCandidates(const std::vector<std::vector<Expr>> &routes,
                       const ResolveProbePath &resolve,
                       std::vector<Assignment> *out) {
  for (const auto &guards : routes) {
    // Walk compatible suggestions lazily. A later conflict backtracks to the
    // earlier disjunction; no Cartesian product of paths is materialized.
    std::function<bool(size_t, const Assignment &)> route;
    route = [&](size_t index, const Assignment &prefix) {
      if (index == guards.size()) {
        out->push_back(prefix);
        return true;
      }
      return VisitGuardCandidates(
          guards[index], true, prefix, resolve,
          [&](const Assignment &next) { return route(index + 1, next); });
    };
    route(0, {});
    for (const auto &guard : guards) {
      for (bool truth : {false, true})
        VisitGuardCandidates(guard, truth, {}, resolve,
                             [&](const Assignment &candidate) {
                               out->push_back(candidate);
                               return true;
                             });
    }
  }
}

struct SourceControls {
  std::set<std::string> locals;
  std::set<std::string> externals;
  std::set<std::string> compiler_externals;
  std::set<std::string> forbidden;
  std::set<std::string> external_defaults;
  std::map<std::string, std::vector<std::string>> aliases;
  std::vector<Expr> expressions;

  void Reads(const Expr &expression, const std::set<std::string> &defined) {
    if (expression.kind == Expr::Kind::Name && !defined.count(expression.text))
      externals.insert(expression.text);
    for (const auto &child : expression.args)
      Reads(child, defined);
  }
  std::set<std::string> Discover(const std::vector<Node> &nodes,
                                 std::set<std::string> defined = {}) {
    for (const auto &node : nodes) {
      Reads(node.expression, defined);
      for (const auto &value : node.defaults)
        Reads(value, defined);
      if (node.kind == Node::Kind::Set) {
        defined.insert(node.text);
      } else if (node.kind == Node::Kind::Capture) {
        Discover(node.body, defined);
        defined.insert(node.text);
      } else if (node.kind == Node::Kind::If) {
        const auto yes = Discover(node.body, defined);
        const auto no = Discover(node.otherwise, defined);
        std::set<std::string> joined;
        std::set_intersection(yes.begin(), yes.end(), no.begin(), no.end(),
                              std::inserter(joined, joined.end()));
        defined = std::move(joined);
      } else if (node.kind == Node::Kind::For) {
        auto inner = defined;
        const auto comma = node.text.find(',');
        inner.insert(node.text.substr(0, comma));
        if (comma != std::string::npos)
          inner.insert(node.text.substr(comma + 1));
        if (node.predicate)
          Reads(*node.predicate, inner);
        inner.insert("loop");
        Discover(node.body, std::move(inner));
        Discover(node.otherwise, defined);
      } else if (node.kind == Node::Kind::Macro) {
        auto inner = defined;
        inner.insert(node.parameters.begin(), node.parameters.end());
        Discover(node.body, std::move(inner));
        defined.insert(node.text);
      } else {
        Discover(node.body, defined);
        Discover(node.otherwise, defined);
      }
    }
    return defined;
  }

  void Expression(const Expr &expression) {
    if (expression.kind == Expr::Kind::Conditional && !expression.args.empty())
      expressions.push_back(expression.args.front());
    if (expression.kind == Expr::Kind::Binary ||
        expression.kind == Expr::Kind::Test ||
        (expression.kind == Expr::Kind::Filter &&
         (expression.text == "default" || expression.text == "d")))
      expressions.push_back(expression);
    for (const auto &child : expression.args)
      Expression(child);
  }
  void Nodes(const std::vector<Node> &nodes) {
    for (const auto &node : nodes) {
      if (node.kind == Node::Kind::If)
        expressions.push_back(node.expression);
      if (node.kind == Node::Kind::Capture) {
        locals.insert(node.text);
      } else if (node.kind == Node::Kind::Set) {
        locals.insert(node.text);
        const Expr *value = &node.expression;
        while (value->kind == Expr::Kind::Filter && !value->args.empty() &&
               (value->text == "default" || value->text == "d" ||
                value->text == "string"))
          value = &value->args.front();
        std::vector<std::string> path;
        if (Path(*value, &path)) {
          if (path.front() == node.text)
            external_defaults.insert(node.text);
          else
            aliases[node.text] = std::move(path);
        }
      } else if (node.kind == Node::Kind::For) {
        const auto comma = node.text.find(',');
        locals.insert(node.text.substr(0, comma));
        if (comma != std::string::npos)
          locals.insert(node.text.substr(comma + 1));
      } else if (node.kind == Node::Kind::Macro) {
        locals.insert(node.text);
        locals.insert(node.parameters.begin(), node.parameters.end());
      }
      Expression(node.expression);
      if (node.predicate)
        Expression(*node.predicate);
      for (const auto &value : node.defaults)
        Expression(value);
      Nodes(node.body);
      Nodes(node.otherwise);
    }
  }
  bool Resolve(std::vector<std::string> *path) const {
    std::set<std::string> seen;
    while (!path->empty()) {
      const auto found = aliases.find(path->front());
      if (found == aliases.end())
        break;
      if (!seen.insert(path->front()).second)
        return false;
      auto next = found->second;
      next.insert(next.end(), path->begin() + 1, path->end());
      *path = std::move(next);
    }
    return !path->empty() && compiler_externals.count(path->front()) &&
           (!locals.count(path->front()) || externals.count(path->front()) ||
            external_defaults.count(path->front())) &&
           path->front() != "loop" && !forbidden.count(path->front());
  }
  void Add(std::vector<Assignment> *candidates) const {
    const ResolveProbePath resolve = [&](std::vector<std::string> *path) {
      return Resolve(path);
    };
    for (const auto &expression : expressions)
      for (bool truth : {false, true})
        VisitGuardCandidates(expression, truth, {}, resolve,
                             [&](const Assignment &candidate) {
                               candidates->push_back(candidate);
                               return true;
                             });
    // Independent single-control variations remain useful even when the
    // analyzer mistakenly loses an entire condition or reaching definition.
    for (const auto &name : externals)
      for (bool value : {false, true})
        Suggest({name}, value ? "true" : "false", {}, resolve,
                [&](const Assignment &candidate) {
                  candidates->push_back(candidate);
                  return true;
                });
    // A truthiness witness is not necessarily in an external control's finite
    // source domain (for example a string compared with enum literals). Try
    // the actual comparison/default literals alongside existing route seeds.
    // Native execution still decides which combinations are valid.
    std::map<std::vector<std::string>, std::set<std::string>> domains;
    const auto add_values = [&](const Expr &target, const Expr &values) {
      std::vector<std::string> path;
      if (!Path(target, &path) || !Resolve(&path))
        return;
      std::string literal;
      if (Literal(values, &literal)) {
        domains[path].insert(literal);
      } else if (values.kind == Expr::Kind::List ||
                 values.kind == Expr::Kind::Tuple) {
        for (const auto &value : values.args)
          if (Literal(value, &literal))
            domains[path].insert(literal);
      }
    };
    for (const auto &expression : expressions) {
      if (expression.kind == Expr::Kind::Binary &&
          expression.args.size() == 2) {
        add_values(expression.args[0], expression.args[1]);
        add_values(expression.args[1], expression.args[0]);
      } else if (expression.kind == Expr::Kind::Filter &&
                 (expression.text == "default" || expression.text == "d") &&
                 !expression.args.empty()) {
        DefaultFilterArguments arguments;
        Diagnostic ignored;
        if (BindDefaultFilter(expression, &arguments, &ignored) &&
            arguments.fallback)
          add_values(expression.args[0], *arguments.fallback);
      }
    }
    // Deduplicate before finite-domain refinement: repeated AST tests often
    // produce the same empty/boolean suggestion, which is not a new input.
    Deduplicate(candidates);
    const size_t seed_count = candidates->size();
    for (size_t i = 0; i < seed_count; ++i)
      for (const auto &[path, values] : domains)
        for (const auto &value : values) {
          auto candidate = (*candidates)[i];
          candidate[path] = value;
          candidates->push_back(std::move(candidate));
        }
    Deduplicate(candidates);
  }
};

std::string ProbeCall::Serialize(bool wire) const {
  const auto arguments_json = Json(arguments);
  return Json(
      {{"id", Quote(id)},
       {"type", Quote("function")},
       {"function", Json({{"name", Quote(name)},
                          {"arguments", wire || !mapped ? Quote(arguments_json)
                                                        : arguments_json}})}});
}

std::string ProbeMessage::Serialize(bool wire) const {
  Object fields{{"role", Quote(role)}, {"content", content}};
  if (!reasoning.empty())
    fields["reasoning_content"] = reasoning;
  if (!call_id.empty())
    fields["tool_call_id"] = Quote(call_id);
  if (!calls.empty()) {
    std::vector<std::string> values;
    for (const auto &call : calls)
      values.push_back(call.Serialize(wire));
    fields["tool_calls"] = Array(values);
  }
  return Json(fields);
}

std::string Messages(const std::vector<ProbeMessage> &messages, bool wire) {
  std::vector<std::string> values;
  for (const auto &message : messages)
    values.push_back(message.Serialize(wire));
  return Array(values);
}

ProbeMessage Message(std::string role, std::string_view content) {
  return {std::move(role), Quote(content), {}, {}, {}};
}

std::vector<ProbeMessage> History(int kind) {
  if (kind == 0)
    return {Message("user", "PROBE_USER")};
  if (kind == 1)
    return {Message("user", "PROBE_USER_OLD"),
            Message("assistant", "PROBE_ASSISTANT_OLD"),
            Message("user", "PROBE_USER")};
  if (kind == 3)
    return {Message("system", "PROBE_SYSTEM"), Message("user", "PROBE_USER")};
  if (kind == 4)
    return {Message("system", "PROBE_SYSTEM")};
  if (kind == 5)
    return {Message("assistant", "PROBE_ASSISTANT_OLD")};
  ProbeMessage previous = Message("assistant", "PROBE_HISTORY_CONTENT");
  previous.calls.push_back(
      {"probe_history_function",
       "probe_history_call",
       {{"probe_history_key", Quote("PROBE_HISTORY_VALUE")}},
       false});
  auto tool = Message("tool", "PROBE_TOOL_RESULT");
  tool.call_id = "probe_history_call";
  return {Message("user", "PROBE_USER_OLD"), std::move(previous),
          std::move(tool), Message("user", "PROBE_USER")};
}

std::string Tools(int count) {
  std::vector<std::string> tools;
  for (int version = 0; version < 2; ++version)
    for (int i = 0; i < count; ++i) {
      const char suffix = version ? 'B' : 'A';
      tools.push_back(
          Json({{"type", Quote("function")},
                {"function",
                 Json({{"name", Quote(std::string("probe_function_") + suffix +
                                      std::to_string(i))},
                       {"description", Quote("Deterministic analysis probe")},
                       {"parameters",
                        "{\"type\":\"object\",\"properties\":{}}"}})}}));
    }
  return Array(tools);
}

bool Fail(std::string_view source, std::string_view source_name, size_t offset,
          const std::string &message, Diagnostic *diagnostic) {
  if (diagnostic) {
    diagnostic->message = message;
    diagnostic->offset = offset;
    LocateDiagnostic(source, source_name, diagnostic);
  }
  return false;
}

size_t Offset(const TextFormatAlternative &format) {
  return format.evidence.empty() ? 0 : format.evidence.front().begin;
}

bool Normalize(const Object &base, const std::vector<ProbeMessage> &original,
               const TextFormatAnalysis &analysis,
               PreparedTemplate &adaptation_selector,
               std::vector<ProbeMessage> *normalized, std::string *error) {
  *normalized = original;
  for (size_t i = 0; i < original.size(); ++i) {
    Object worker = base;
    worker[analysis.adaptation_message_binding] = original[i].Serialize(true);
    worker[analysis.adaptation_message_index_binding] = std::to_string(i);
    const size_t count = std::max<size_t>(1, original[i].calls.size());
    bool content_observed = false;
    for (size_t j = 0; j < count; ++j) {
      if (!original[i].calls.empty()) {
        worker[analysis.adaptation_call_binding] =
            original[i].calls[j].Serialize(true);
        worker[analysis.adaptation_call_index_binding] = std::to_string(j);
      } else {
        worker.erase(analysis.adaptation_call_binding);
        worker.erase(analysis.adaptation_call_index_binding);
      }
      int64_t mask = -1, zero = -1;
      if (!adaptation_selector.SelectFormat(Json(worker), &mask, &zero, error))
        return false;
      TextAdaptation projection;
      if (zero != 0 || !DecodeTextAdaptation(mask, &projection)) {
        *error = "adaptation selector returned an invalid feature mask";
        return false;
      }
      content_observed |= projection.content_observes_representation;
      if (!original[i].calls.empty())
        (*normalized)[i].calls[j].mapped = projection.arguments_need_mapping &&
                                           !projection.arguments_observe_string;
    }
    // Every worker observes the original message/environment. One call route
    // preserving representation keeps the message's original content for all
    // calls; an earlier nonobserving route must never erase that information.
    if (!content_observed && original[i].content == "null")
      (*normalized)[i].content = Quote("");
  }
  return true;
}

bool VisitTemplateInputs(
    const Template &original, const GeneratedTemplate &input,
    const TextFormatAnalysis &analysis, const TextFormatBindings &bindings,
    const std::function<InputVisit(const TemplateInput &)> &visit) {
  SourceControls source_controls;
  source_controls.Discover(original.body);
  source_controls.Nodes(original.body);
  source_controls.compiler_externals.insert(input.external_bindings.begin(),
                                            input.external_bindings.end());
  source_controls.forbidden.insert(input.protected_bindings.begin(),
                                   input.protected_bindings.end());
  for (const auto &[name, unused] : bindings.strings)
    source_controls.forbidden.insert(name);
  // These original-source inputs have explicit probe domains below. They are
  // not free kwargs, and Apply() cannot replace their owned histories/tools.
  source_controls.forbidden.insert("messages");
  source_controls.forbidden.insert("tools");
  for (const auto &[name, unused] : analysis.predicate_bindings)
    source_controls.forbidden.insert(name);
  for (const auto &[name, unused] : analysis.selector_binding_expressions)
    source_controls.forbidden.insert(name);
  source_controls.forbidden.insert(analysis.adaptation_message_binding);
  source_controls.forbidden.insert(analysis.adaptation_message_index_binding);
  source_controls.forbidden.insert(analysis.adaptation_call_binding);
  source_controls.forbidden.insert(analysis.adaptation_call_index_binding);
  const ResolveProbePath resolve = [&](std::vector<std::string> *path) {
    return source_controls.Resolve(path);
  };
  // Original-source controls must run even when an incomplete analysis happens
  // to cover every format it declared on the default input. Route suggestions
  // are only search work after those independent counterexamples are checked.
  std::vector<Assignment> candidates{Assignment{}};
  source_controls.Add(&candidates);
  const size_t mandatory_candidates = candidates.size();
  std::vector<Assignment> route_candidates;
  CollectCandidates(analysis.format_route_guards, resolve, &route_candidates);
  source_controls.Add(&route_candidates);
  candidates.insert(candidates.end(), route_candidates.begin(),
                    route_candidates.end());
  std::set<std::string> visited;
  for (size_t candidate_index = 0; candidate_index < candidates.size();
       ++candidate_index) {
    const auto &candidate = candidates[candidate_index];
    for (int history_kind = 0; history_kind < 6; ++history_kind) {
      const auto history = History(history_kind);
      for (int tools_kind = 0; tools_kind < 4; ++tools_kind) {
        Object environment;
        for (const auto &[key, value] : bindings.strings)
          environment[key] = Quote(value);
        environment["add_generation_prompt"] = "true";
        Apply(candidate, &environment);
        // The shared environment always supplies this binding. Missing raw
        // request control is represented by the projector's default true,
        // rather than an impossible undefined internal builtin.
        if (!environment.count("add_generation_prompt"))
          environment["add_generation_prompt"] = "true";
        // Native-owned bindings cannot be replaced by probe suggestions for a
        // local source alias. They always describe actual generated probe data.
        environment["messages"] = Messages(history, true);
        if (tools_kind == 0)
          environment.erase("tools");
        else if (tools_kind == 1)
          environment["tools"] = "null";
        else if (tools_kind == 2)
          environment["tools"] = "[]";
        else
          environment["tools"] = Tools(2);
        for (const auto &[key, value] : bindings.strings)
          environment[key] = Quote(value);
        const auto raw_live_json = Json(environment);
        if (!visited.insert(raw_live_json).second)
          continue;
        const auto action = visit({environment, history, candidate_index,
                                   candidate_index >= mandatory_candidates,
                                   history_kind, tools_kind});
        if (action == InputVisit::Fail)
          return false;
        if (action == InputVisit::Stop)
          return true;
      }
    }
  }
  return true;
}

} // namespace hrx::text::serve::internal
