// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/analysis.h"
#include "lib/jinja/ast_tools.h"

#include <algorithm>
#include <iterator>
#include <utility>

namespace hrx::jinja {
namespace {

using Names = std::set<std::string>;

Names ScanBindings(const std::vector<Node> &nodes, Names defined, Names &free) {
  auto read = [&](const Expr &expression, const Names &scope) {
    VisitSyntax(expression, [&](const Expr &value) {
      if (value.kind == Expr::Kind::Name && !scope.count(value.text))
        free.insert(value.text);
    });
  };
  for (const auto &node : nodes) {
    read(node.expression, defined);
    for (const auto &value : node.defaults)
      read(value, defined);
    switch (node.kind) {
    case Node::Kind::Set:
    case Node::Kind::Capture:
      if (node.kind == Node::Kind::Capture)
        ScanBindings(node.body, defined, free);
      VisitBindingTargets(node, [&](std::string_view root) {
        const auto name = std::string(root);
        if (root.size() == node.text.size()) {
          defined.insert(name);
        } else if (!defined.count(name)) {
          free.insert(name);
        }
      });
      break;
    case Node::Kind::If: {
      const auto yes = ScanBindings(node.body, defined, free);
      const auto no = ScanBindings(node.otherwise, std::move(defined), free);
      defined.clear();
      std::set_intersection(yes.begin(), yes.end(), no.begin(), no.end(),
                            std::inserter(defined, defined.end()));
      break;
    }
    case Node::Kind::For: {
      auto inner = defined;
      VisitBindingTargets(node,
                          [&](std::string_view name) { inner.emplace(name); });
      if (node.predicate)
        read(*node.predicate, inner);
      inner.insert("loop");
      ScanBindings(node.body, std::move(inner), free);
      ScanBindings(node.otherwise, defined, free);
      break;
    }
    case Node::Kind::Macro: {
      auto inner = defined;
      inner.insert(node.parameters.begin(), node.parameters.end());
      ScanBindings(node.body, std::move(inner), free);
      defined.insert(node.text);
      break;
    }
    case Node::Kind::Generation:
      ScanBindings(node.body, defined, free);
      break;
    case Node::Kind::Text:
    case Node::Kind::Output:
      break;
    }
  }
  return defined;
}

void CollectCalls(const std::vector<Node> &nodes, const Node *owner,
                  bool module, MacroAnalysis &analysis) {
  Names seen;
  for (const auto &node : nodes) {
    const auto *frame = owner;
    if (node.kind == Node::Kind::Macro) {
      frame = &node;
      analysis.declarations.push_back(&node);
      if ((!module || !seen.insert(node.text).second) &&
          !analysis.unsupported_macro)
        analysis.unsupported_macro = &node;
    }
    auto visit = [&](const Expr &expr) {
      if (expr.kind != Expr::Kind::Call || expr.args.empty() ||
          expr.args[0].kind != Expr::Kind::Name ||
          !analysis.definitions.count(expr.args[0].text))
        return;
      if (frame)
        analysis.macro_calls.push_back({&expr, frame});
      else
        analysis.root_calls.push_back(&expr);
    };
    VisitSyntax(node.expression, visit);
    if (node.predicate)
      VisitSyntax(*node.predicate, visit);
    for (const auto &value : node.defaults)
      VisitSyntax(value, visit);
    CollectCalls(node.body, frame, false, analysis);
    CollectCalls(node.otherwise, frame, false, analysis);
  }
}

} // namespace

void VisitBindingTargets(const Node &node,
                         const std::function<void(std::string_view)> &visit) {
  std::string_view text = node.text;
  switch (node.kind) {
  case Node::Kind::For:
    while (!text.empty()) {
      const auto comma = text.find(',');
      visit(text.substr(0, comma));
      if (comma == std::string_view::npos)
        break;
      text.remove_prefix(comma + 1);
    }
    break;
  case Node::Kind::Set:
  case Node::Kind::Capture:
    visit(text.substr(0, text.find('.')));
    break;
  case Node::Kind::Macro:
    visit(text);
    for (const auto &parameter : node.parameters)
      visit(parameter);
    break;
  default:
    break;
  }
}

std::set<std::string> SourceNames(const std::vector<Node> &nodes) {
  Names names;
  auto add = [&](std::string_view name) { names.emplace(name); };
  VisitSyntax(
      nodes, [&](const Node &node) { VisitBindingTargets(node, add); },
      [&](const Expr &expr) {
        if (expr.kind == Expr::Kind::Name)
          add(expr.text);
      });
  return names;
}

std::set<std::string> BoundNames(const std::vector<Node> &nodes) {
  Names names;
  auto add = [&](std::string_view name) { names.emplace(name); };
  VisitSyntax(
      nodes,
      [&](const Node &node) {
        VisitBindingTargets(node, add);
        if (node.kind == Node::Kind::For)
          names.insert("loop");
      },
      [](const Expr &) {});
  return names;
}

std::set<std::string> FreeNames(const std::vector<Node> &nodes) {
  Names result;
  ScanBindings(nodes, {}, result);
  return result;
}

MacroAnalysis AnalyzeMacros(const std::vector<Node> &nodes) {
  MacroAnalysis analysis;
  Names ambiguous;
  for (const auto &node : nodes) {
    if (node.kind != Node::Kind::Macro || ambiguous.count(node.text))
      continue;
    if (!analysis.definitions.emplace(node.text, &node).second) {
      analysis.definitions.erase(node.text);
      ambiguous.insert(node.text);
    }
  }
  CollectCalls(nodes, nullptr, true, analysis);
  return analysis;
}

} // namespace hrx::jinja
