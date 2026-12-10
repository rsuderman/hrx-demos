// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/text_control.h"
#include "lib/text/serve/control_module.h"
#include "lib/text/serve/output_emitter.h"
#include "lib/text/serve/request_emitter.h"
#include <utility>

namespace hrx::text::serve {
using hrx::jinja::Diagnostic;
using hrx::jinja::GeneratedTemplate;
using hrx::jinja::internal::LoomText;
using hrx::jinja::internal::SymbolRef;
using internal::ControlModule;
namespace {
void EmitInputSeparator(std::string_view name, std::string_view value,
                        ControlModule &module) {
  module.Literal(std::string(name) + ".bytes", value);
  module.Own(std::string(name));
  module.body += "func.def public " + SymbolRef{std::string(name)} +
                 "() -> (buffer) {\n  %value = global.load " +
                 SymbolRef{std::string(name) + ".bytes"} +
                 " : buffer\n"
                 "  func.return %value : buffer\n}\n";
}
void EmitUnavailableInput(std::string_view name, bool text_argument,
                          std::string_view diagnostic, ControlModule &module) {
  module.Literal(std::string(name) + ".diagnostic", diagnostic);
  module.Own(std::string(name));
  module.body += "func.def public " + SymbolRef{std::string(name)} +
                 (text_argument ? "(%text: buffer)" : "()") +
                 " -> (buffer) {\n  %false = scalar.constant 0 : i32\n"
                 "  %diagnostic = global.load " +
                 SymbolRef{std::string(name) + ".diagnostic"} +
                 (LoomText{" : buffer\n  func.call "} + SymbolRef{"require"} +
                  R"LOOM((%false, %diagnostic) : (i32, buffer)
  %empty = buffer.constant utf8("") : buffer
  func.return %empty : buffer
}
)LOOM");
}
bool EmitInputPreparation(const std::string &source_name,
                          const AnalyzedTemplate &analyzed,
                          std::string_view terminal,
                          GeneratedTemplate &generated,
                          Diagnostic *diagnostic) {
  ControlModule module;
  generated.helper_requirements = {"lib/text/generated_input/prepare.loom"};
  auto &source = module.body;
  {
    module.Declare(
        {"require"},
        {{"i32", "buffer"}, {}, {"condition", "diagnostic"}, "input", false});
    module.Declare({"text.json_quote"}, {{"buffer"}, {"buffer"}, {"value"}});
    module.Declare({"text.input_set_member"}, {{"buffer", "buffer", "buffer"},
                                               {"buffer"},
                                               {"object", "key", "value"}});
  }
  if (analyzed.continuation) {
    const auto &continuation = *analyzed.continuation;
    module.Literal("generated_input.text_binding", continuation.text_binding);
    source +=
        module.Functions(
            {"text.input_user_continuation"},
            LoomText{"func.def public "} +
                SymbolRef{"text.input_user_continuation"} +
                "(%text: buffer) -> (buffer) {\n  %globals = func.call " +
                SymbolRef{"text.template_globals"} +
                "() : () -> (buffer)\n  %key = global.load " +
                SymbolRef{"generated_input.text_binding"} +
                " : buffer\n  %quoted = func.call " +
                SymbolRef{"text.json_quote"} +
                "(%text) : (buffer) -> (buffer)\n  %environment = func.call " +
                SymbolRef{"text.input_set_member"} +
                R"LOOM((%globals, %key, %quoted) : (buffer, buffer, buffer) -> (buffer)
  %fragment = func.call )LOOM") +
        SymbolRef{continuation.renderer.entrypoint} +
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
    EmitUnavailableInput("text.input_user_continuation", true, message, module);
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
    EmitInputSeparator("text.input_open_separator", *closure, module);
    EmitInputSeparator("text.input_terminated_separator",
                       std::string_view(*closure).substr(terminal.size()),
                       module);
  } else {
    const auto message =
        source_name +
        ": continued input has no source-qualified terminal closure";
    EmitUnavailableInput("text.input_open_separator", false, message, module);
    EmitUnavailableInput("text.input_terminated_separator", false, message,
                         module);
  }
  source +=
      module.Functions(
          {"chat_reasoning"},
          LoomText{"func.def public "} + SymbolRef{"chat_reasoning"} +
              "() -> (i32, i32, i32) {\n  %enabled = scalar.constant ") +
      std::to_string(analyzed.reasoning.enabled ? 1 : 0) +
      " : i32\n  %efforts = scalar.constant " +
      std::to_string(analyzed.reasoning.effort_mask) +
      " : i32\n  %default = scalar.constant " +
      std::to_string(analyzed.reasoning.default_effort) +
      " : i32\n  func.return %enabled, %efforts, %default : i32, i32, i32\n}\n";
  return module.Publish(generated, diagnostic);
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
  GeneratedTemplate input;
  if (!EmitInputPreparation(std::string(source.source_name()), analyzed,
                            terminal, input, diagnostic))
    return false;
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

  *out = std::move(combined);
  return true;
}

} // namespace hrx::text::serve
