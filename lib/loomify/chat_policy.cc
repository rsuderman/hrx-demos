// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/chat_policy.h"
#include "lib/text/serve/text_control.h"
#include <memory>
#include <string_view>
#include <utility>

namespace hrx::loomify_gguf {
namespace {
bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}
bool TemplateError(const jinja::Diagnostic &diagnostic, std::string *error) {
  return Fail(error, diagnostic.source_name + ":" +
                         std::to_string(diagnostic.line) + ":" +
                         std::to_string(diagnostic.column) + ": " +
                         diagnostic.message);
}
} // namespace
bool PrepareGeneratedText(
    const ChatTemplateSelection &selected, FILE *gguf,
    const model::TextMetadata &metadata,
    const std::optional<PublicationTokenFacts> &publication,
    std::string_view tokenizer_json,
    const hrx::text::serve::TemplateAnalysisOptions &analysis_options,
    PreparedTextControl *out, std::string *error) {
  if (!out || !gguf)
    return Fail(error, "generated text preparation needs GGUF and output");

  jinja::Diagnostic diagnostic;
  std::unique_ptr<jinja::SourceTemplate> source;
  jinja::GeneratedTemplate renderer;
  if (!hrx::text::serve::PrepareTextSource(selected.source_text,
                                           selected.source_key, &source,
                                           &renderer, &diagnostic))
    return TemplateError(diagnostic, error);

  PreparedTokenBindings token_bindings;
  if (!PrepareTokenBindings(renderer.external_bindings, metadata,
                            tokenizer_json, &token_bindings, error))
    return false;
  hrx::text::analysis::TextFormatBindings globals;
  globals.strings = token_bindings.globals();
  hrx::text::serve::AnalyzedTemplate analyzed;
  if (!hrx::text::serve::internal::AnalyzeTemplate(
          *source, renderer, globals, analysis_options, &analyzed, &diagnostic))
    return TemplateError(diagnostic, error);

  std::vector<std::string> frame_suffixes;
  frame_suffixes.reserve(analyzed.format.alternatives.size());
  for (const auto &format : analyzed.format.alternatives)
    frame_suffixes.insert(frame_suffixes.end(), format.frame_endings.begin(),
                          format.frame_endings.end());
  BoundTokenPolicy tokens;
  // The output parsers consume marker bytes, not individual token IDs. They
  // impose no additional atomic-token requirements on template literals.
  if (!FinalizeTokenPolicy(gguf, token_bindings, metadata, publication,
                           frame_suffixes, {}, &tokens, error))
    return false;

  auto protected_names = analyzed.renderer.protected_bindings;
  protected_names.insert(protected_names.end(),
                         token_bindings.global_names().begin(),
                         token_bindings.global_names().end());
  jinja::GeneratedTemplate combined;
  if (!hrx::text::serve::ComposeTextControl(
          *source, analyzed, globals, protected_names,
          tokens.common_frame_terminal ? std::string_view(tokens.terminal.piece)
                                       : std::string_view(),
          &combined, &diagnostic))
    return TemplateError(diagnostic, error);

  PreparedTextControl prepared;
  prepared.token_source = std::move(tokens.text_source);
  prepared.source = prepared.token_source + combined.source;
  prepared.helper_requirements = std::move(combined.helper_requirements);
  prepared.roots = {"chat_begin",    "chat_message",   "chat_end",
                    "complete_text", "render_tool",    "output_next",
                    "parse_tools",   "chat_reasoning", "prepare_input"};
  *out = std::move(prepared);
  if (error)
    error->clear();
  return true;
}

bool SelectChatTemplateSource(const model::TextMetadata &metadata,
                              const std::optional<std::string> &template_name,
                              ChatTemplateSelection *out, std::string *error) {
  if (!out)
    return Fail(error, "chat template selection needs an output slot");
  if (template_name && template_name->empty())
    return Fail(error, "chat template name must not be empty");
  if (!metadata.template_issues.empty()) {
    const auto &issue = metadata.template_issues.front();
    return Fail(error, "invalid chat template metadata at " + issue.source_key +
                           ": " + issue.message);
  }
  const model::ChatTemplateSource *selected = nullptr;
  if (template_name) {
    for (const auto &candidate : metadata.templates) {
      if (!candidate.name || *candidate.name != *template_name)
        continue;
      if (!candidate.listed)
        return Fail(error, "chat template is not listed: " + *template_name);
      if (selected)
        return Fail(error,
                    "duplicate selected chat template: " + *template_name);
      selected = &candidate;
    }
    if (!selected)
      return Fail(error, "chat template name is absent: " + *template_name);
  } else {
    for (const auto &candidate : metadata.templates)
      if (!candidate.name) {
        if (selected)
          return Fail(error, "multiple scalar chat template defaults");
        selected = &candidate;
      }
    if (!selected) {
      for (const auto &candidate : metadata.templates)
        if (candidate.listed) {
          if (selected)
            return Fail(error,
                        "named chat templates require an explicit selection");
          selected = &candidate;
        }
    }
    if (!selected)
      return Fail(error, "GGUF has no selectable chat template");
  }
  ChatTemplateSelection result;
  result.source_key = selected->source_key;
  result.template_name = selected->name;
  result.source_text = selected->text;
  *out = std::move(result);
  if (error)
    error->clear();
  return true;
}

} // namespace hrx::loomify_gguf
