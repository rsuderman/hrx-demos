// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/text_control.h"
#include "lib/text/serve/output_emitter.h"
#include "lib/text/serve/request_emitter.h"
#include <utility>

namespace hrx::text::serve {
using hrx::jinja::Diagnostic;
using hrx::jinja::GeneratedTemplate;
namespace {
std::string Hex(std::string_view text) {
  constexpr char digits[] = "0123456789abcdef";
  std::string encoded;
  encoded.reserve(text.size() * 2);
  for (unsigned char c : text) {
    encoded.push_back(digits[c >> 4]);
    encoded.push_back(digits[c & 15]);
  }
  return encoded;
}
void EmitInputBytes(std::string_view symbol, std::string_view value,
                    std::string *source) {
  *source += "global.rodata.def @" + std::string(symbol) + " = bytes(\"" +
             Hex(value) + "\")\n";
}
void EmitInputSeparator(std::string_view name, std::string_view value,
                        std::string *source) {
  EmitInputBytes(std::string(name) + ".bytes", value, source);
  *source += "func.def public @" + std::string(name) +
             "() -> (buffer) {\n  %value = global.load @" + std::string(name) +
             ".bytes : buffer\n"
             "  func.return %value : buffer\n}\n";
}
void EmitUnavailableInput(std::string_view name, bool text_argument,
                          std::string_view diagnostic, std::string *source) {
  EmitInputBytes(std::string(name) + ".diagnostic", diagnostic, source);
  *source += "func.def public @" + std::string(name) +
             (text_argument ? "(%text: buffer)" : "()") +
             " -> (buffer) {\n  %false = scalar.constant 0 : i32\n"
             "  %diagnostic = global.load @" +
             std::string(name) +
             ".diagnostic : buffer\n"
             "  func.call @require(%false, %diagnostic) : (i32, buffer)\n"
             "  %empty = buffer.constant utf8(\"\") : buffer\n"
             "  func.return %empty : buffer\n}\n";
}
GeneratedTemplate EmitInputPreparation(const std::string &source_name,
                                       const AnalyzedTemplate &analyzed,
                                       std::string_view terminal) {
  GeneratedTemplate generated;
  generated.helper_requirements = {"lib/text/generated_input/prepare.loom"};
  auto &source = generated.source;
  source = R"(
func.decl import("input") @require(%condition: i32, %diagnostic: buffer)
func.decl @text.json_quote(%value: buffer) -> (buffer)
func.decl @text.input_set_member(%object: buffer, %key: buffer, %value: buffer) -> (buffer)
)";
  if (analyzed.continuation) {
    const auto &continuation = *analyzed.continuation;
    EmitInputBytes("generated_input.text_binding", continuation.text_binding,
                   &source);
    source +=
        "func.def public @text.input_user_continuation(%text: buffer) -> (buffer) {\n"
        "  %globals = func.call @text.template_globals() : () -> (buffer)\n"
        "  %key = global.load @generated_input.text_binding : buffer\n"
        "  %quoted = func.call @text.json_quote(%text) : (buffer) -> (buffer)\n"
        "  %environment = func.call @text.input_set_member(%globals, %key, %quoted) : (buffer, buffer, buffer) -> (buffer)\n"
        "  %fragment = func.call @" +
        continuation.renderer.entrypoint +
        "(%environment) : (buffer) -> (buffer)\n"
        "  func.return %fragment : buffer\n}\n";
  } else {
    const auto &diagnostic = analyzed.continuation_diagnostic;
    const auto message =
        source_name + ":" + std::to_string(diagnostic.line) + ":" +
        std::to_string(diagnostic.column) + ": " +
        (diagnostic.message.empty()
             ? "history-free continued USER recipe is unavailable"
             : diagnostic.message);
    EmitUnavailableInput("text.input_user_continuation", true, message,
                         &source);
  }

  // The default-qualified USER product supplies its actual closure. Without
  // it, agreement of every accepted format still proves one universal closure
  // for RENDERED continuations, independently of USER recipe availability.
  std::optional<std::string> closure;
  if (analyzed.continuation) {
    closure = analyzed.continuation->assistant_closure;
  } else if (!analyzed.format.alternatives.empty()) {
    closure = analyzed.format.alternatives.front().frame_suffix;
    for (const auto &format : analyzed.format.alternatives)
      if (format.frame_suffix != *closure) {
        closure.reset();
        break;
      }
  }
  if (closure && !terminal.empty() &&
      closure->compare(0, terminal.size(), terminal) == 0 &&
      closure->find_first_not_of(" \t\r\n\f\v", terminal.size()) ==
          std::string::npos) {
    EmitInputSeparator("text.input_open_separator", *closure, &source);
    EmitInputSeparator("text.input_terminated_separator",
                       std::string_view(*closure).substr(terminal.size()),
                       &source);
  } else {
    const auto message =
        source_name +
        ": continued input has no source-qualified terminal closure";
    EmitUnavailableInput("text.input_open_separator", false, message, &source);
    EmitUnavailableInput("text.input_terminated_separator", false, message,
                         &source);
  }
  return generated;
}
} // namespace

bool PrepareTextSource(std::string_view source, std::string_view source_name,
                       std::unique_ptr<hrx::jinja::SourceTemplate> *owner,
                       GeneratedTemplate *renderer, Diagnostic *diagnostic) {
  if (!owner || !renderer) {
    if (diagnostic) {
      *diagnostic = Diagnostic{};
      diagnostic->message =
          "text source preparation needs source owner and renderer outputs";
      hrx::jinja::LocateDiagnostic(source, source_name, diagnostic);
    }
    return false;
  }
  std::unique_ptr<hrx::jinja::SourceTemplate> parsed;
  GeneratedTemplate generated;
  if (!hrx::jinja::SourceTemplate::Parse(source, source_name, &parsed,
                                         diagnostic) ||
      !hrx::jinja::internal::CompileTemplate(*parsed, &generated, diagnostic))
    return false;
  *owner = std::move(parsed);
  *renderer = std::move(generated);
  return true;
}

bool ComposeTextControl(const hrx::jinja::SourceTemplate &source,
                        const AnalyzedTemplate &analyzed,
                        const analysis::TextFormatBindings &bindings,
                        const std::vector<std::string> &protected_names,
                        std::string_view terminal, GeneratedTemplate *out,
                        Diagnostic *diagnostic) {
  if (!out) {
    if (diagnostic) {
      *diagnostic = Diagnostic{};
      diagnostic->message = "text control composition needs an output slot";
      hrx::jinja::LocateDiagnostic(source.source(), source.source_name(),
                                   diagnostic);
    }
    return false;
  }
  TextTurnControls turn;
  if (!internal::EmitTextTurnControls(source, analyzed.renderer,
                                      analyzed.format, bindings, &turn,
                                      diagnostic, !terminal.empty())) {
    hrx::jinja::LocateDiagnostic(source.source(), source.source_name(),
                                 diagnostic);
    return false;
  }
  auto admitted_names = protected_names;
  admitted_names.insert(admitted_names.end(),
                        turn.omitted_request_bindings.begin(),
                        turn.omitted_request_bindings.end());
  GeneratedTemplate adapters, output;
  if (!EmitRequestAdapters(source.source_name(), analyzed.format,
                           analyzed.adaptation_selector, bindings,
                           admitted_names, &adapters, diagnostic) ||
      !EmitOutputParser(source.source_name(), analyzed.format, &output,
                        diagnostic)) {
    hrx::jinja::LocateDiagnostic(source.source(), source.source_name(),
                                 diagnostic);
    return false;
  }

  GeneratedTemplate host;
  host.helper_requirements = {"lib/text/generated_input/host.loom"};
  auto input = EmitInputPreparation(std::string(source.source_name()), analyzed,
                                    terminal);
  std::vector<GeneratedTemplate> products{analyzed.renderer, analyzed.selector,
                                          adapters, output, turn.renderer};
  if (analyzed.continuation)
    products.push_back(analyzed.continuation->renderer);
  products.push_back(std::move(input));
  products.push_back(std::move(host));
  GeneratedTemplate combined;
  if (!hrx::jinja::CombineGeneratedTemplates(
          products, analyzed.renderer.entrypoint, &combined, diagnostic))
    return false;

  combined.source +=
      "func.def public @chat_reasoning() -> (i32, i32, i32) {\n"
      "  %enabled = scalar.constant " +
      std::to_string(analyzed.reasoning.enabled ? 1 : 0) +
      " : i32\n  %efforts = scalar.constant " +
      std::to_string(analyzed.reasoning.effort_mask) +
      " : i32\n  %default = scalar.constant " +
      std::to_string(analyzed.reasoning.default_effort) +
      " : i32\n  func.return %enabled, %efforts, %default : i32, i32, i32\n}\n";
  *out = std::move(combined);
  return true;
}

} // namespace hrx::text::serve
