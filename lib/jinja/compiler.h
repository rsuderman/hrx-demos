// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_COMPILER_H_
#define HRX_SOLUTIONS_LIB_JINJA_COMPILER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "lib/jinja/ast.h"
#include "lib/jinja/diagnostic.h"
#include "lib/jinja/named_inputs.h"

namespace hrx::jinja {

struct Template;
struct Expr;
namespace internal {
class LoomModuleBuilder;
}

// Compiler-owned plain immutable entry literal. Its exact declaration remains
// in the standalone product; callers may append wrappers but must not edit it.
// Canonical macro fragments and manually appended globals own their literals
// separately and are deliberately outside this metadata.
struct GeneratedLiteral {
  std::string symbol;
  std::string bytes;
  std::string declaration;
};

// Compiler-owned closed group of macros and their immutable literal
// definitions. Metadata is retained through composition; source stays a
// complete standalone product. Callers may append wrappers but must not edit a
// fragment's source.
struct GeneratedMacroFragment {
  std::string prefix;
  std::string identity;
  std::string source;
  std::vector<std::string> symbols;
};

// A finite decision table over stable predicate results. The prelude retains
// the original evaluation and validation; each bit pattern selects one value.
struct DecisionProgram {
  Template prelude;
  std::vector<Expr> predicates;
  std::vector<int64_t> selections;
};

// An owned, source-derived renderer. Helpers identify finite BUILD-owned
// inputs, never paths or implementations supplied by template text.
struct GeneratedTemplate {
  std::string source;
  std::string entrypoint;
  std::vector<std::string> helper_requirements;
  // Environment reads emitted by this compiler, including guarded/default
  // paths. These are binding-discovery facts, not mandatory-token requirements.
  std::vector<std::string> external_bindings;
  // Compiler runtime capabilities read through the environment; ordinary
  // source identifiers are not a guessed reserved-name blacklist.
  std::vector<std::string> protected_bindings;
  std::vector<GeneratedMacroFragment> macro_fragments;
  // The selected root's direct input names in binding order.
  std::vector<std::string> native_input_bindings;
  std::vector<GeneratedLiteral> literals;
  // Immutable compiler ownership at composition. Serving callers may append
  // raw wrappers to source; the builder-owned prefix and records stay exact.
  // Products assembled solely from raw wrappers leave this empty.
  std::shared_ptr<const internal::LoomModuleBuilder> module;
};

// Compiles the supported template language to direct Loom control flow over an
// explicit JSON environment. Leaves *out unchanged on failure. This operation
// performs no file I/O, template-revision recognition or serving policy
// selection.
bool CompileTemplate(std::string_view source, std::string_view source_name,
                     GeneratedTemplate *out, Diagnostic *diagnostic);

// Lowers an analyzer-owned assistant recipe AST with the renderer's existing
// expressions, filters, scopes and macros. No source reparsing or recipe
// interpreter is involved. The buffer-returning recipe entrypoint and its
// private symbols are distinct from the prompt renderer and selectors, allowing
// them to share one linked product. Failure preserves *out.
bool CompileTemplateRenderer(std::string_view original_source,
                             std::string_view source_name,
                             const Template &renderer_slice,
                             GeneratedTemplate *out, Diagnostic *diagnostic,
                             std::string_view symbol_suffix = {},
                             const NamedInputs *inputs = nullptr);

// Lowers an AST whose emitted result is a pair of i64 integer literals through
// the same expression/scope machinery as text compilation. The caller validates
// one pair per returning path, no pair emission from loops, and domain-specific
// literal ranges, and supplies the entrypoint/private symbol
// identities and any direct inputs. Failure
// preserves *out.
bool CompileTemplateIntegerPair(std::string_view original_source,
                                std::string_view source_name,
                                const Template &slice,
                                std::string_view entrypoint,
                                std::string_view symbol_prefix,
                                GeneratedTemplate *out, Diagnostic *diagnostic,
                                const NamedInputs *inputs = nullptr);

// Composes owned compiler products before native LINK. Their one-line helper
// declarations are deduplicated only when identical; conflicting declarations
// fail. Equivalent compiler-owned closed macro groups share their first
// definition and private symbols; differing groups retain separate names.
// Eligible compiler-owned entry literals share their first exact-byte
// definition. Metadata remains valid through nested composition; unrecorded
// globals and canonical macro-owned literals keep their separate ownership. The
// selected root is copied, and helper requirements retain first-use order.
// Failure preserves *out. This accepts compiler output, not arbitrary Loom.
bool CombineGeneratedTemplates(const std::vector<GeneratedTemplate> &parts,
                               std::string_view entrypoint,
                               GeneratedTemplate *out, Diagnostic *diagnostic);

// Reads a declared string fallback for an unshadowed external name from the
// existing source AST. Accepts default/d with an explicit literal fallback,
// positional or default_value=, an optional boolean expression and consistent
// repeated declarations. This describes Undefined fallback, not defined-falsy
// admission or successful eager argument evaluation; it never executes or
// changes rendering. Failure preserves *out and reports its location.
bool ReadTemplateStringDefault(std::string_view source,
                               std::string_view source_name,
                               std::string_view variable_name, std::string *out,
                               Diagnostic *diagnostic);

class SourceTemplate;
namespace internal {
// Publishes a checked builder or leaves the existing product unchanged.
bool SetGeneratedModule(LoomModuleBuilder module, GeneratedTemplate &product,
                        Diagnostic *diagnostic);

// Clones a compiler-owned product with all module-local symbols relocated.
bool SuffixGeneratedTemplate(GeneratedTemplate &product,
                             std::string_view suffix, Diagnostic *diagnostic);

bool CompileTemplateDecisionTable(
    std::string_view original_source, std::string_view source_name,
    const DecisionProgram &program, std::string_view entrypoint,
    std::string_view symbol_prefix, const NamedInputs &inputs,
    GeneratedTemplate *out, Diagnostic *diagnostic);

// Finite default/d binding only. Null slots denote omitted arguments. Binding
// performs no evaluation; consumers retain the original child evaluation order.
struct DefaultFilterArguments {
  const Expr *fallback = nullptr;
  const Expr *boolean = nullptr;
};
bool BindDefaultFilter(const Expr &expression, DefaultFilterArguments *out,
                       Diagnostic *diagnostic);
// Original-source consumers share ownership and parsing on the package path.
// Every lowering still validates its actual product AST independently.
bool CompileTemplate(const SourceTemplate &source, GeneratedTemplate *out,
                     Diagnostic *diagnostic);
bool ReadTemplateStringDefault(const SourceTemplate &source,
                               std::string_view variable_name, std::string *out,
                               Diagnostic *diagnostic);
} // namespace internal

} // namespace hrx::jinja

#endif
