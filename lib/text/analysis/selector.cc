// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/selector.h"
#include "lib/text/analysis/format_analysis.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <utility>

namespace hrx::text::analysis {
using jinja::Diagnostic;
using jinja::Expr;
using jinja::GeneratedTemplate;
using jinja::Node;
using jinja::Template;
namespace {
// The analyzer emits an ordinary source AST slice with one terminal literal
// pair, not a new expression language. Check its result shape before using the
// renderer's lowering. Bits 0/1/2 denote possible numbers of emitted pairs on
// paths that return normally; bit2 saturates at two. A raising path has no
// bits.
class SelectorShape {
public:
  SelectorShape(Diagnostic *diagnostic, TemplateSelectorKind kind)
      : diagnostic_(diagnostic), kind_(kind) {}

  bool Check(const Template &ast) {
    const auto paths = Nodes(ast.body, false);
    if (!failed_ && paths != (1u << 1))
      Fail(0,
           "selector must emit exactly one selection on every returning path");
    return !failed_;
  }

private:
  void Fail(size_t offset, std::string message) {
    if (!failed_) {
      diagnostic_->offset = offset;
      diagnostic_->message = std::move(message);
    }
    failed_ = true;
  }

  static unsigned Sequence(unsigned before, unsigned after) {
    unsigned result = 0;
    for (unsigned a = 0; a != 3; ++a)
      for (unsigned b = 0; b != 3; ++b)
        if ((before & (1u << a)) && (after & (1u << b)))
          result |= 1u << std::min(a + b, 2u);
    return result;
  }

  unsigned Nodes(const std::vector<Node> &nodes, bool loop) {
    unsigned paths = 1;
    for (const auto &node : nodes) {
      unsigned next = 1;
      switch (node.kind) {
      case Node::Kind::Text:
        if (!node.text.empty())
          Fail(node.offset, "selector slice cannot emit template text");
        break;
      case Node::Kind::Output: {
        const auto &expression = node.expression;
        if (expression.kind == Expr::Kind::Call && !expression.args.empty() &&
            expression.args[0].kind == Expr::Kind::Name &&
            expression.args[0].text == "raise_exception") {
          next = 0;
          break;
        }
        if (loop) {
          Fail(node.offset, "selector loops cannot emit a selection");
          break;
        }
        if (expression.kind != Expr::Kind::List ||
            expression.args.size() != 2) {
          Fail(node.offset,
               "selector output must be [format_id, startup_mode]");
          break;
        }
        for (size_t i = 0; i != 2; ++i) {
          const auto &value = expression.args[i];
          int64_t scalar = -1;
          const auto parsed = std::from_chars(
              value.text.data(), value.text.data() + value.text.size(), scalar);
          if (value.kind != Expr::Kind::Integer || parsed.ec != std::errc{} ||
              parsed.ptr != value.text.data() + value.text.size() ||
              scalar < 0 ||
              (i == 1 &&
               scalar > (kind_ == TemplateSelectorKind::Format ? 2 : 0))) {
            Fail(
                value.offset,
                kind_ == TemplateSelectorKind::Format
                    ? "selector requires nonnegative literal format_id and startup_mode 0..2"
                    : "adaptation selector requires [nonnegative literal route, 0]");
            break;
          }
        }
        next = 1u << 1;
        break;
      }
      case Node::Kind::If:
        next = Nodes(node.body, loop) | Nodes(node.otherwise, loop);
        break;
      case Node::Kind::For:
        Nodes(node.body, true);
        Nodes(node.otherwise, true);
        break;
      case Node::Kind::Generation:
        next = Nodes(node.body, loop);
        break;
      case Node::Kind::Set:
      case Node::Kind::Capture:
      case Node::Kind::Macro:
        // Macros retain their original string-returning semantics. Their output
        // is a value computed by a source expression, not a selection emission.
        break;
      }
      paths = Sequence(paths, next);
    }
    return paths;
  }

  Diagnostic *diagnostic_;
  TemplateSelectorKind kind_;
  bool failed_ = false;
};

} // namespace

bool CompileTemplateSelector(std::string_view original_source,
                             std::string_view source_name,
                             const Template &selector_slice,
                             GeneratedTemplate *out, Diagnostic *diagnostic,
                             TemplateSelectorKind kind,
                             const jinja::AdaptationWorkerBindings *workers) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out) {
    error.message = "template selector compilation needs an output slot";
  } else if (kind != TemplateSelectorKind::Adaptation && workers) {
    error.message = "worker operands require an adaptation selector";
  } else if (kind == TemplateSelectorKind::Adaptation && !workers) {
    error.message = "adaptation selector requires analyzer worker bindings";
  } else if (SelectorShape(&error, kind).Check(selector_slice) &&
             jinja::CompileTemplateIntegerPair(
                 original_source, source_name, selector_slice,
                 kind == TemplateSelectorKind::Format
                     ? "jinja.select_format"
                     : "jinja.select_adaptation",
                 kind == TemplateSelectorKind::Format ? "jinja.selector."
                                                      : "jinja.adaptation.",
                 &result, &error, workers)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = Diagnostic{};
    return true;
  }
  jinja::LocateDiagnostic(original_source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CompileAdaptationSelector(std::string_view source, std::string_view name,
                               const TextFormatAnalysis &analysis,
                               GeneratedTemplate *out, Diagnostic *diagnostic) {
  const jinja::AdaptationWorkerBindings workers{
      {analysis.adaptation_message_binding,
       analysis.adaptation_message_index_binding,
       analysis.adaptation_call_binding,
       analysis.adaptation_call_index_binding}};
  if (analysis.compact_adaptation)
    return jinja::internal::CompileCompactAdaptation(
        source, name, *analysis.compact_adaptation, workers, out, diagnostic);
  return CompileTemplateSelector(
      source, name, analysis.adaptation_selector_template, out, diagnostic,
      TemplateSelectorKind::Adaptation, &workers);
}

} // namespace hrx::text::analysis
