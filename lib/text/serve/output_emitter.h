// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_OUTPUT_EMITTER_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_OUTPUT_EMITTER_H_

#include "lib/jinja/compiler.h"
#include "lib/text/analysis/format_analysis.h"

namespace hrx::text::serve {

// Emits finalized AnalyzeTextFormat output over shared bounded mechanics. JSON
// wire facts must be present exactly for JSON envelopes; malformed producer
// facts are rejected without classifying source patterns again. The
// scanner reads the source-selected format from opaque state. The fixed a401
// tool hook has no request/state. Alternatives must share one parser or a
// source-proved disjoint JSON/tagged envelope union; other ambiguity fails.
// Finite tagged captures lower to direct bounded operations and the native XML
// backend. Returns only this component; the package owns composition. Failure
// preserves *out and identifies conflicting source facts.
bool EmitOutputParser(std::string_view source_name,
                      const analysis::TextFormatAnalysis &analysis,
                      hrx::jinja::GeneratedTemplate *out,
                      hrx::jinja::Diagnostic *diagnostic);

} // namespace hrx::text::serve
#endif
