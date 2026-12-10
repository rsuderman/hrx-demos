// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_TEXT_CONTROL_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_TEXT_CONTROL_H_

#include "lib/jinja/compiler.h"
#include "lib/jinja/source_template.h"
#include "lib/text/serve/template_analysis.h"
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::text::serve {

// Parses and compiles the original source once, discovering consumed bindings
// before the caller prepares token globals. The source owner stays live through
// analysis and composition; both output slots are unchanged on failure.
bool PrepareTextSource(std::string_view source, std::string_view source_name,
                       std::unique_ptr<hrx::jinja::SourceTemplate> *owner,
                       hrx::jinja::GeneratedTemplate *renderer,
                       hrx::jinja::Diagnostic *diagnostic);

// Composes the already-analyzed source after the caller finalizes tokens using
// its analyzed suffixes. Inputs are concrete declared bindings, protected names
// and terminal bytes; no GGUF/tokenizer/model policy is consulted here. The
// returned product owns all source and helper metadata. Failure preserves *out.
bool ComposeTextControl(const hrx::jinja::SourceTemplate &source,
                        const AnalyzedTemplate &analyzed,
                        const analysis::TextFormatBindings &bindings,
                        const std::vector<std::string> &protected_names,
                        std::string_view terminal,
                        hrx::jinja::GeneratedTemplate *out,
                        hrx::jinja::Diagnostic *diagnostic);

} // namespace hrx::text::serve
#endif
