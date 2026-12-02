// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/compiler.h"
#include "lib/jinja/emission.h"
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/analysis.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/parser.h"
#include "lib/jinja/source_template.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace hrx::jinja {
namespace {

using internal::Lowering;
using internal::LoweringProduct;

// Validate one exact compiler-owned declaration outside quoted text/comments.
// This recognizes the supplied declaration, not arbitrary globals or Loom IR.
bool FindLiteralDeclaration(std::string_view source,
                            const GeneratedLiteral &literal, size_t *offset) {
  if (literal.symbol.empty() ||
      std::any_of(
          literal.symbol.begin(), literal.symbol.end(),
          [](unsigned char c) { return !internal::IsOwnedSymbolCharacter(c); }))
    return false;
  std::string expected;
  internal::AppendBufferLiteral(literal.symbol, literal.bytes, &expected);
  if (literal.declaration != expected)
    return false;
  size_t found = std::string_view::npos;
  for (size_t i = 0; i < source.size();) {
    if ((i == 0 || source[i - 1] == '\n') &&
        source.substr(i, expected.size()) == expected) {
      if (found != std::string_view::npos)
        return false;
      found = i;
      i += expected.size();
    } else if (!internal::SkipOwnedOpaqueSpan(source, &i)) {
      ++i;
    }
  }
  if (found == std::string_view::npos)
    return false;
  *offset = found;
  return true;
}

// Admit only fixed member observations of the exact synthetic binding. Reject
// every rebinding and every whole-object use, including all macro captures and
// defaults, so macro closure identity and calling conventions stay unchanged.
bool CompletionExpression(const Expr &e, const CompletionWorkerBindings &w,
                          bool macro = false) {
  const auto bound = [&](const Expr &v) {
    return v.kind == Expr::Kind::Name &&
           (v.text == w.assistant_name || v.text == w.formatted_tools_name);
  };
  if (!macro &&
      (e.kind == Expr::Kind::GetAttr ||
       (e.kind == Expr::Kind::GetItem && e.args.size() == 2 &&
        e.args[1].kind == Expr::Kind::String)) &&
      !e.args.empty() && e.args[0].kind == Expr::Kind::Name &&
      e.args[0].text == w.assistant_name)
    return true;
  if (bound(e))
    return !macro && e.text == w.formatted_tools_name;
  if (e.kind == Expr::Kind::Call && !e.args.empty() &&
      (e.args[0].kind == Expr::Kind::GetAttr ||
       e.args[0].kind == Expr::Kind::GetItem) &&
      !e.args[0].args.empty() && bound(e.args[0].args[0]))
    return false;
  return std::all_of(e.args.begin(), e.args.end(), [&](const Expr &a) {
    return CompletionExpression(a, w, macro);
  });
}
bool CompletionNodes(const std::vector<Node> &nodes,
                     const CompletionWorkerBindings &w, bool macro = false) {
  for (const auto &n : nodes) {
    const auto rebound = [&](const std::string &name) {
      if (n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture ||
          n.kind == Node::Kind::For || n.kind == Node::Kind::Macro) {
        const auto comma = n.text.find(',');
        if (n.text == name || n.text == name + "." ||
            n.text.rfind(name + ".", 0) == 0 ||
            (comma != std::string::npos && (n.text.substr(0, comma) == name ||
                                            n.text.substr(comma + 1) == name)))
          return true;
      }
      return std::find(n.parameters.begin(), n.parameters.end(), name) !=
             n.parameters.end();
    };
    if (rebound(w.assistant_name) || rebound(w.formatted_tools_name))
      return false;
    const bool nested_macro = macro || n.kind == Node::Kind::Macro;
    if (!CompletionExpression(n.expression, w, nested_macro) ||
        (n.predicate && !CompletionExpression(*n.predicate, w, nested_macro)) ||
        !std::all_of(
            n.defaults.begin(), n.defaults.end(),
            [&](const Expr &e) { return CompletionExpression(e, w, true); }) ||
        !CompletionNodes(n.body, w, nested_macro) ||
        !CompletionNodes(n.otherwise, w, nested_macro))
      return false;
  }
  return true;
}

// This is a source-declaration query, not a value/dataflow evaluator. A whole
// source shadowing check deliberately keeps its supported external-name shape
// conservative and independent of result-variable names or template identities.
class StringDefaultQuery {
public:
  StringDefaultQuery(std::string_view variable, Diagnostic *diagnostic)
      : variable_(variable), diagnostic_(diagnostic) {}

  bool Run(const Template &ast, std::string *out) {
    CheckShadowing(ast.body);
    if (failed_)
      return false;
    ReadNodes(ast.body);
    if (failed_)
      return false;
    if (!found_) {
      Fail(first_use_.value_or(0),
           "no literal default declaration found for external name '" +
               std::string(variable_) + "'");
      return false;
    }
    *out = std::move(value_);
    return true;
  }

private:
  void Fail(size_t offset, std::string message) {
    if (!failed_ && diagnostic_) {
      diagnostic_->offset = offset;
      diagnostic_->message = std::move(message);
    }
    failed_ = true;
  }
  bool TargetContains(std::string_view target) const {
    size_t begin = 0;
    do {
      const auto end = target.find(',', begin);
      if (target.substr(begin,
                        end == std::string_view::npos ? end : end - begin) ==
          variable_)
        return true;
      if (end == std::string_view::npos)
        break;
      begin = end + 1;
    } while (begin < target.size());
    return false;
  }
  void CheckShadowing(const std::vector<Node> &nodes) {
    for (const auto &node : nodes) {
      bool shadowed =
          ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
           node.text == variable_) ||
          (node.kind == Node::Kind::For && TargetContains(node.text)) ||
          (node.kind == Node::Kind::Macro &&
           (node.text == variable_ ||
            std::find(node.parameters.begin(), node.parameters.end(),
                      variable_) != node.parameters.end()));
      if (shadowed)
        Fail(node.offset, "external name '" + std::string(variable_) +
                              "' is shadowed by a source binding");
      CheckShadowing(node.body);
      CheckShadowing(node.otherwise);
    }
  }
  void RecordFirstUse(const Expr &expr) {
    if (!first_use_ && expr.kind == Expr::Kind::Name && expr.text == variable_)
      first_use_ = expr.offset;
  }
  void ReadExpression(const Expr &expr) {
    RecordFirstUse(expr);
    if (expr.kind == Expr::Kind::Filter &&
        (expr.text == "default" || expr.text == "d") && !expr.args.empty() &&
        expr.args[0].kind == Expr::Kind::Name &&
        expr.args[0].text == variable_) {
      const auto prefix = "default declaration for external name '" +
                          std::string(variable_) + "' ";
      internal::DefaultFilterArguments arguments;
      Diagnostic binding;
      if (!internal::BindDefaultFilter(expr, &arguments, &binding)) {
        Fail(binding.offset, binding.message);
      } else if (!arguments.fallback) {
        Fail(expr.offset,
             prefix + "must have exactly one explicit fallback argument");
      } else if (arguments.fallback->kind != Expr::Kind::String) {
        Fail(arguments.fallback->offset,
             prefix + "requires a STRING literal fallback");
      } else if (found_ && value_ != arguments.fallback->text) {
        Fail(expr.offset, "conflicting literal defaults for external name '" +
                              std::string(variable_) + "'");
      } else {
        found_ = true;
        value_ = arguments.fallback->text;
      }
    }
    for (const auto &arg : expr.args)
      ReadExpression(arg);
  }
  void ReadNodes(const std::vector<Node> &nodes) {
    for (const auto &node : nodes) {
      ReadExpression(node.expression);
      if (node.predicate && !first_use_)
        VisitSyntax(*node.predicate,
                    [&](const Expr &expr) { RecordFirstUse(expr); });
      for (const auto &value : node.defaults)
        ReadExpression(value);
      ReadNodes(node.body);
      ReadNodes(node.otherwise);
    }
  }
  std::string_view variable_;
  Diagnostic *diagnostic_;
  std::string value_;
  std::optional<size_t> first_use_;
  bool found_ = false;
  bool failed_ = false;
};

} // namespace

bool internal::BindDefaultFilter(const Expr &expression,
                                 DefaultFilterArguments *out,
                                 Diagnostic *diagnostic) {
  DefaultFilterArguments result;
  size_t positional = 0;
  bool keyword_seen = false;
  for (size_t i = 1; i < expression.args.size(); ++i) {
    const auto &argument = expression.args[i];
    const auto keyword = KeywordAt(expression, i);
    const Expr **slot = nullptr;
    std::string error;
    if (keyword.empty()) {
      if (keyword_seen)
        error = "default positional argument follows a keyword";
      else if (positional >= 2)
        error = "default accepts at most two arguments";
      else
        slot = positional++ == 0 ? &result.fallback : &result.boolean;
    } else {
      keyword_seen = true;
      if (keyword == "default_value")
        slot = &result.fallback;
      else if (keyword == "boolean")
        slot = &result.boolean;
      else
        error = "default supports only default_value and boolean arguments";
    }
    if (slot && *slot)
      error = "default received multiple values for an argument";
    if (!error.empty()) {
      if (diagnostic) {
        diagnostic->offset = argument.offset;
        diagnostic->message = std::move(error);
      }
      return false;
    }
    *slot = &argument;
  }
  *out = result;
  return true;
}

bool internal::CompileTemplate(const SourceTemplate &unit,
                               GeneratedTemplate *out, Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  Diagnostic error;
  if (!out) {
    error.message = "chat template compilation needs an output slot";
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  GeneratedTemplate generated;
  Lowering lowering(source, &error);
  if (!lowering.Run(unit.ast(), &generated, &unit.macro_analysis())) {
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  *out = std::move(generated);
  if (diagnostic)
    *diagnostic = Diagnostic{};
  return true;
}

bool internal::CompileCompactAdaptation(std::string_view original_source,
                                        std::string_view source_name,
                                        const CompactDecisionProgram &program,
                                        const AdaptationWorkerBindings &workers,
                                        GeneratedTemplate *out,
                                        Diagnostic *diagnostic) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out) {
    error.message = "compact adaptation compilation needs an output slot";
  } else if (Lowering(original_source, &error, LoweringProduct::CompactDecision,
                      {}, "jinja.select_adaptation", "jinja.adaptation.",
                      &workers, &program)
                 .Run(program.prelude, &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  LocateDiagnostic(original_source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CompileTemplateIntegerPair(std::string_view original_source,
                                std::string_view source_name,
                                const Template &slice,
                                std::string_view entrypoint,
                                std::string_view symbol_prefix,
                                GeneratedTemplate *out, Diagnostic *diagnostic,
                                const AdaptationWorkerBindings *workers) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out) {
    error.message = "template integer-pair compilation needs an output slot";
  } else if (Lowering(original_source, &error, LoweringProduct::IntegerPair, {},
                      entrypoint, symbol_prefix, workers)
                 .Run(slice, &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  LocateDiagnostic(original_source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CompileTemplateRenderer(std::string_view original_source,
                             std::string_view source_name,
                             const Template &renderer_slice,
                             GeneratedTemplate *out, Diagnostic *diagnostic,
                             std::string_view symbol_suffix,
                             const CompletionWorkerBindings *workers) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out) {
    error.message = "template recipe compilation needs an output slot";
  } else if (
      symbol_suffix.find_first_not_of(
          "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
      std::string_view::npos) {
    error.message = "template recipe symbol suffix must be an identifier";
  } else if (Lowering(original_source, &error, LoweringProduct::Recipe,
                      symbol_suffix, {}, {}, nullptr, nullptr,
                      workers && !workers->assistant_name.empty() &&
                              !workers->formatted_tools_name.empty() &&
                              workers->assistant_name !=
                                  workers->formatted_tools_name &&
                              CompletionNodes(renderer_slice.body, *workers)
                          ? workers
                          : nullptr)
                 .Run(renderer_slice, &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = Diagnostic{};
    return true;
  }
  LocateDiagnostic(original_source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CombineGeneratedTemplates(const std::vector<GeneratedTemplate> &parts,
                               std::string_view entrypoint,
                               GeneratedTemplate *out, Diagnostic *diagnostic) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out || parts.empty() || entrypoint.empty()) {
    error.message =
        "generated template composition needs products, root and output";
  } else {
    result.entrypoint = std::string(entrypoint);
    std::map<std::string, std::string> declarations;
    std::map<std::pair<std::string, std::string>, size_t> fragments;
    std::map<std::string, std::string> literal_symbols;
    std::map<std::string, size_t> literal_bytes;
    for (const auto &part : parts) {
      if (part.entrypoint == entrypoint) {
        result.adaptation_workers = part.adaptation_workers;
        result.completion_workers = part.completion_workers;
      }
      auto part_source = part.source;
      std::map<std::string, std::string> renames;
      std::set<std::string> macro_symbols;
      for (const auto &fragment : part.macro_fragments) {
        for (const auto &symbol : fragment.symbols)
          macro_symbols.insert(fragment.prefix + symbol);
        const auto concrete = internal::FragmentSource(fragment);
        const auto at = part_source.find(concrete);
        if (concrete.empty() || at == std::string::npos ||
            part_source.find(concrete, at + concrete.size()) !=
                std::string::npos) {
          error.message = "invalid compiler-owned macro fragment source";
          break;
        }
        const auto key = std::make_pair(fragment.identity, fragment.source);
        const auto [found, inserted] =
            fragments.emplace(key, result.macro_fragments.size());
        if (inserted) {
          result.macro_fragments.push_back(fragment);
        } else {
          const auto &retained = result.macro_fragments[found->second];
          if (fragment.symbols != retained.symbols) {
            error.message = "conflicting compiler-owned macro fragment symbols";
            break;
          }
          part_source.erase(at, concrete.size());
          for (const auto &symbol : fragment.symbols)
            renames.emplace(fragment.prefix + symbol, retained.prefix + symbol);
        }
      }
      if (!error.message.empty())
        break;
      // Validate all records before removing anything; repeated identical
      // metadata is harmless, while an owned symbol cannot change its bytes.
      std::set<std::string> seen_literals;
      std::vector<std::pair<size_t, const GeneratedLiteral *>> literals;
      for (const auto &literal : part.literals) {
        size_t at;
        if (macro_symbols.count(literal.symbol) ||
            !FindLiteralDeclaration(part_source, literal, &at)) {
          error.message = "invalid compiler-owned literal declaration";
          break;
        }
        const auto [previous, inserted] =
            literal_symbols.emplace(literal.symbol, literal.bytes);
        if (!inserted && previous->second != literal.bytes) {
          error.message = "conflicting compiler-owned literal symbol";
          break;
        }
        if (seen_literals.insert(literal.symbol).second)
          literals.emplace_back(at, &literal);
      }
      if (!error.message.empty())
        break;
      std::vector<std::pair<size_t, size_t>> removed_literals;
      for (const auto &[at, literal] : literals) {
        const auto [retained, inserted] =
            literal_bytes.emplace(literal->bytes, result.literals.size());
        if (inserted) {
          result.literals.push_back(*literal);
        } else {
          const auto &first = result.literals[retained->second];
          removed_literals.emplace_back(at, literal->declaration.size());
          if (literal->symbol != first.symbol)
            renames.emplace(literal->symbol, first.symbol);
        }
      }
      // Offsets refer to the validated part; erase from the end to keep them.
      std::sort(removed_literals.rbegin(), removed_literals.rend());
      for (const auto &[at, size] : removed_literals)
        part_source.erase(at, size);
      part_source = internal::RewriteSymbols(part_source, renames, '@');
      std::istringstream source(part_source);

      std::string line;
      while (std::getline(source, line)) {
        if (line.rfind("func.decl ", 0) == 0) {
          const auto begin = line.find('@'), end = line.find('(', begin);
          if (begin == std::string::npos || end == std::string::npos) {
            error.message = "invalid compiler-generated helper declaration";
            break;
          }
          const auto symbol = line.substr(begin, end - begin);
          const auto previous = declarations.find(symbol);
          if (previous != declarations.end()) {
            if (previous->second != line)
              error.message =
                  "conflicting generated helper declaration: " + symbol;
            if (!error.message.empty())
              break;
            continue;
          }
          declarations.emplace(symbol, line);
        }
        result.source += line;
        result.source += '\n';
      }
      if (!error.message.empty())
        break;
      for (const auto &helper : part.helper_requirements)
        if (std::find(result.helper_requirements.begin(),
                      result.helper_requirements.end(),
                      helper) == result.helper_requirements.end())
          result.helper_requirements.push_back(helper);
      for (const auto &name : part.external_bindings)
        if (std::find(result.external_bindings.begin(),
                      result.external_bindings.end(),
                      name) == result.external_bindings.end())
          result.external_bindings.push_back(name);
      for (const auto &name : part.protected_bindings)
        if (std::find(result.protected_bindings.begin(),
                      result.protected_bindings.end(),
                      name) == result.protected_bindings.end())
          result.protected_bindings.push_back(name);
    }
    if (error.message.empty()) {
      *out = std::move(result);
      if (diagnostic)
        *diagnostic = Diagnostic{};
      return true;
    }
  }
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool internal::ReadTemplateStringDefault(const SourceTemplate &unit,
                                         std::string_view variable_name,
                                         std::string *out,
                                         Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  Diagnostic error;
  std::string result;
  if (!out) {
    error.message = "source default query needs an output slot";
  } else if (variable_name.empty()) {
    error.message = "source default query needs an external variable name";
  } else if (StringDefaultQuery(variable_name, &error)
                 .Run(unit.ast(), &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = Diagnostic{};
    return true;
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CompileTemplate(std::string_view source, std::string_view source_name,
                     GeneratedTemplate *out, Diagnostic *diagnostic) {
  if (!out) {
    Diagnostic error;
    error.message = "chat template compilation needs an output slot";
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  std::unique_ptr<SourceTemplate> unit;
  return SourceTemplate::Parse(source, source_name, &unit, diagnostic) &&
         internal::CompileTemplate(*unit, out, diagnostic);
}

bool ReadTemplateStringDefault(std::string_view source,
                               std::string_view source_name,
                               std::string_view variable_name, std::string *out,
                               Diagnostic *diagnostic) {
  if (!out || variable_name.empty()) {
    Diagnostic error;
    error.message =
        !out ? "source default query needs an output slot"
             : "source default query needs an external variable name";
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  std::unique_ptr<SourceTemplate> unit;
  return SourceTemplate::Parse(source, source_name, &unit, diagnostic) &&
         internal::ReadTemplateStringDefault(*unit, variable_name, out,
                                             diagnostic);
}

} // namespace hrx::jinja
