// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_ANALYSIS_H_
#define HRX_SOLUTIONS_LIB_JINJA_ANALYSIS_H_

#include "lib/jinja/ast.h"

#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::jinja {

// Visits an assignment's root, a loop's targets, or a macro's name and
// parameters. A dotted assignment observes its receiver and does not create a
// new variable.
void VisitBindingTargets(const Node &,
                         const std::function<void(std::string_view)> &);

// Identifiers occurring anywhere in the syntax. BoundNames also reserves the
// implicit loop name wherever a loop introduces it.
std::set<std::string> SourceNames(const std::vector<Node> &);
std::set<std::string> BoundNames(const std::vector<Node> &);

// Conservative reads before a definition in the current lexical scope.
// Definitions escape an if only when both arms define the same name.
std::set<std::string> FreeNames(const std::vector<Node> &);

struct MacroCallSite {
  const Expr *expression;
  // Defaults belong to their macro.
  const Node *owner;
};

struct MacroAnalysis {
  std::map<std::string, const Node *> definitions;
  std::vector<const Expr *> root_calls;
  std::vector<MacroCallSite> macro_calls;
  std::vector<const Node *> declarations;
  const Node *unsupported_macro = nullptr;
};

// Resolves only unique module declarations. Retains calls in macro bodies
// and defaults with their owning frame so they need not be treated as callers.
MacroAnalysis AnalyzeMacros(const std::vector<Node> &);

} // namespace hrx::jinja
#endif // HRX_SOLUTIONS_LIB_JINJA_ANALYSIS_H_
