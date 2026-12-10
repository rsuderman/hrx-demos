// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/pattern_lowering.h"
#include "lib/jinja/ast_tools.h"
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
using hrx::jinja::MakeMember;
using hrx::jinja::MakeName;
RecipeBuilder::RecipeBuilder(const TextFormatAnalysis &analysis,
                             std::string_view source)
    : analysis_(analysis), source_(source) {
  assistant_ = Fresh("assistant");
  formatted_tools_ = Fresh("formatted_tools");
  ordinal_ = Fresh("ordinal");
}
bool RecipeBuilder::BuildContinuation(const TextUserContinuation &continuation,
                                      Template *out, std::string *error) {
  continuation_ = &continuation;
  out->body = continuation.prelude.body;
  Bind({}, &out->body);
  return Parts(continuation.pattern, {}, &out->body, error);
}
bool RecipeBuilder::RetainMacroDeclarations(Template *out, std::string *error) {
  if (analysis_.selector_prelude_size >
      analysis_.selector_template.body.size()) {
    *error = "invalid recipe dependency prefix";
    return false;
  }
  std::set<std::string> calls;
  const auto gather = [&](const std::vector<Node> &nodes) {
    VisitSyntax(
        nodes, [](const Node &) {},
        [&](const Expr &expr) {
          if (expr.kind == Expr::Kind::Call && !expr.args.empty() &&
              expr.args[0].kind == Expr::Kind::Name)
            calls.insert(expr.args[0].text);
        });
  };
  gather(out->body);
  // Selector dependencies include historical workers too. Retain only macros
  // actually called by this native recipe, then their source dependencies.
  for (size_t prior = 0; prior != calls.size();) {
    prior = calls.size();
    for (size_t i = 0; i < analysis_.selector_prelude_size; ++i) {
      const auto &node = analysis_.selector_template.body[i];
      if (node.kind == Node::Kind::Macro && calls.count(node.text))
        gather({node});
    }
  }
  std::vector<Node> body;
  for (size_t i = 0; i < analysis_.selector_prelude_size; ++i) {
    const auto &node = analysis_.selector_template.body[i];
    if (node.kind == Node::Kind::Macro && calls.count(node.text))
      body.push_back(node);
  }
  body.insert(body.end(), out->body.begin(), out->body.end());
  out->body = std::move(body);
  return true;
}
bool RecipeBuilder::BuildTurn(
    const std::vector<TextFormatPart> &parts,
    const std::vector<TextFormatPart> &first_call_prefix, Template *out,
    std::string *error, std::string_view last_call_suffix) {
  turn_ = true;
  last_call_suffix_ = last_call_suffix;
  first_call_prefix_ = &first_call_prefix;
  Bind({}, &out->body);
  return Parts(parts, {}, &out->body, error) &&
         RetainMacroDeclarations(out, error);
}
bool RecipeBuilder::BuildCall(const std::vector<TextFormatPart> &parts,
                              Template *out, std::string *error) {
  native_call_ = true;
  Context context{assistant_, {}, {}, true};
  Bind(context, &out->body);
  return Parts(parts, context, &out->body, error) &&
         RetainMacroDeclarations(out, error);
}
std::string RecipeBuilder::Fresh(const char *suffix) {
  std::string result = "__loomify_recipe_" + std::string(suffix);
  while (source_.find(result) != std::string_view::npos ||
         Bindings().count(result) || names_.count(result))
    result += '_';
  names_.insert(result);
  return result;
}
bool RecipeBuilder::Semantic(TextCapture capture, const Context &context,
                             Expr *out) {
  if (continuation_) {
    if (capture != TextCapture::Content)
      return false;
    *out = MakeName(continuation_->text_binding);
    return true;
  }
  switch (capture) {
  case TextCapture::Content:
    *out = MakeMember(MakeName(assistant_), "content");
    return true;
  case TextCapture::Reasoning:
    *out = MakeMember(MakeName(assistant_), "reasoning_content");
    return true;
  case TextCapture::CallsValue:
    *out = MakeMember(MakeName(assistant_), "tool_calls");
    return true;
  case TextCapture::CallRecord:
    if (context.call.empty())
      return false;
    *out = MakeName(context.call);
    return true;
  case TextCapture::FunctionRecord:
    if (context.call.empty())
      return false;
    *out = MakeMember(MakeName(context.call), "function");
    return true;
  case TextCapture::FunctionName:
  case TextCapture::Arguments:
    if (context.call.empty())
      return false;
    *out =
        MakeMember(MakeMember(MakeName(context.call), "function"),
                   capture == TextCapture::FunctionName ? "name" : "arguments");
    return true;
  case TextCapture::ArgumentKey:
  case TextCapture::ArgumentValue:
    if (context.key.empty())
      return false;
    *out = MakeName(capture == TextCapture::ArgumentKey ? context.key
                                                        : context.value);
    return true;
  case TextCapture::ArgumentLast:
    if (!context.loop || context.key.empty())
      return false;
    *out = MakeMember(MakeName("loop"), "last");
    return true;
  case TextCapture::RepeatFirst:
  case TextCapture::RepeatIndex:
  case TextCapture::RepeatLast:
    if (!context.loop)
      return false;
    if (native_call_ && context.key.empty()) {
      if (capture == TextCapture::RepeatLast)
        return false;
      *out = MakeName(ordinal_);
      if (capture == TextCapture::RepeatFirst) {
        Expr comparison;
        comparison.kind = Expr::Kind::Binary;
        comparison.text = "==";
        Expr zero;
        zero.kind = Expr::Kind::Integer;
        zero.text = "0";
        comparison.args = {*out, zero};
        *out = std::move(comparison);
      }
      return true;
    }
    *out = MakeMember(MakeName("loop"),
                      capture == TextCapture::RepeatFirst  ? "first"
                      : capture == TextCapture::RepeatLast ? "last"
                                                           : "index0");
    return true;
  default:
    return false;
  }
}
void RecipeBuilder::Bind(const Context &context, std::vector<Node> *out) {
  for (const auto &[name, capture] : Bindings()) {
    Expr value;
    if (!Semantic(capture, context, &value))
      continue;
    Node set;
    set.kind = Node::Kind::Set;
    set.text = name;
    set.expression = std::move(value);
    out->push_back(std::move(set));
  }
}
bool RecipeBuilder::Parts(const std::vector<TextFormatPart> &parts,
                          const Context &context, std::vector<Node> *out,
                          std::string *error) {
  for (const auto &part : parts) {
    Node node;
    node.offset = part.source.begin;
    node.end = part.source.end;
    switch (part.capture) {
    case TextCapture::Literal:
      node.kind = Node::Kind::Text;
      node.text = part.literal;
      break;
    case TextCapture::Choice:
      node.kind = Node::Kind::If;
      node.expression = part.predicate;
      for (const auto *statements :
           {&part.body_error_statements, &part.otherwise_error_statements}) {
        if (statements->body.size() > 1) {
          *error = "source-statement error must retain one failing loop header";
          return false;
        }
        for (const auto &statement : statements->body)
          if (statement.kind != Node::Kind::For || statement.predicate ||
              !statement.body.empty() || !statement.otherwise.empty() ||
              !statement.defaults.empty() || !statement.parameters.empty()) {
            *error = "unsupported source-statement error slice";
            return false;
          }
      }
      if ((part.body_error.kind != Expr::Kind::None &&
           !part.body_error_statements.body.empty()) ||
          (part.otherwise_error.kind != Expr::Kind::None &&
           !part.otherwise_error_statements.body.empty())) {
        *error = "source error arm has two validation representations";
        return false;
      }
      if (!part.body_error_statements.body.empty()) {
        node.body = part.body_error_statements.body;
      } else if (part.HasBodyError()) {
        Node failure;
        failure.kind = Node::Kind::Output;
        failure.expression = part.body_error;
        node.body.push_back(std::move(failure));
      } else if (!Parts(part.body, context, &node.body, error)) {
        return false;
      }
      if (!part.otherwise_error_statements.body.empty()) {
        node.otherwise = part.otherwise_error_statements.body;
      } else if (part.HasOtherwiseError()) {
        Node failure;
        failure.kind = Node::Kind::Output;
        failure.expression = part.otherwise_error;
        node.otherwise.push_back(std::move(failure));
      } else if (!Parts(part.otherwise, context, &node.otherwise, error)) {
        return false;
      }
      break;
    case TextCapture::RepeatCalls: {
      if (turn_) {
        node.kind = Node::Kind::If;
        node.expression = MakeName(formatted_tools_);
        if (!Parts(*first_call_prefix_, {}, &node.body, error))
          return false;
        Node fragment;
        fragment.kind = Node::Kind::Output;
        fragment.expression = MakeName(formatted_tools_);
        node.body.push_back(std::move(fragment));
        if (!last_call_suffix_.empty()) {
          Node suffix;
          suffix.kind = Node::Kind::Text;
          suffix.text = std::string(last_call_suffix_);
          node.body.push_back(std::move(suffix));
        }
        break;
      }
      if (continuation_) {
        *error = "continued USER recipe needs an unavailable call record";
        return false;
      }
      node.kind = Node::Kind::For;
      node.text = Fresh("call");
      node.expression = MakeMember(MakeName(assistant_), "tool_calls");
      Context inner{node.text, {}, {}, true};
      Bind(inner, &node.body);
      if (!Parts(part.body, inner, &node.body, error))
        return false;
      break;
    }
    case TextCapture::RepeatArguments: {
      if (context.call.empty()) {
        *error = "argument repetition outside a call recipe";
        return false;
      }
      node.kind = Node::Kind::For;
      Context inner{context.call, Fresh("key"), Fresh("value"), true};
      node.text = inner.key + ',' + inner.value;
      node.expression.kind = Expr::Kind::Filter;
      node.expression.text = "items";
      node.expression.args = {MakeMember(
          MakeMember(MakeName(context.call), "function"), "arguments")};
      if (part.value_expression.kind != Expr::Kind::None)
        node.expression = part.value_expression;
      Bind(inner, &node.body);
      if (!Parts(part.body, inner, &node.body, error))
        return false;
      break;
    }
    default:
      if (part.value_expression.kind == Expr::Kind::None) {
        *error = "capture recipe has no resolved source transform";
        return false;
      }
      node.kind = Node::Kind::Output;
      node.expression = part.value_expression;
      break;
    }
    out->push_back(std::move(node));
  }
  return true;
}
const std::map<std::string, TextCapture> &RecipeBuilder::Bindings() const {
  return continuation_ ? continuation_->predicate_bindings
                       : analysis_.predicate_bindings;
}

} // namespace hrx::text::serve::internal
