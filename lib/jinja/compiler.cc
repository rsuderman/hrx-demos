// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/compiler.h"
#include "lib/jinja/emission.h"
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

constexpr std::string_view kMacroPrefix = "jinja.fragment.";

std::string FragmentSource(const GeneratedMacroFragment &fragment) {
  std::map<std::string, std::string> names;
  for (const auto &symbol : fragment.symbols)
    names.emplace(std::string(kMacroPrefix) + symbol, fragment.prefix + symbol);
  return internal::RewriteSymbols(fragment.source, names, '@');
}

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

// Values use native JSON kinds with decoded string data and an explicit
// Undefined kind. The helper functions operate on values, never syntax nodes.
enum class KnownKind {
  Unknown,
  String,
  Integer,
  Floating,
  Boolean,
  None,
  Undefined,
  List,
  Tuple,
  Mapping,
  Callable,
};
struct Value {
  std::string data;
  std::string kind;
  // A property established by construction or a typed operation, never inferred
  // from a source variable name. JSON number kind1 alone may contain a float.
  KnownKind known = KnownKind::Unknown;
  // Tuple literals share JSON storage for existing finite operations, but list
  // addition must not silently acquire tuple semantics through a value merge.
  bool tuple_data = false;
  // Present only when construction proved a native value. Fresh structured
  // results and macro/loop parameters intentionally drop this SSA provenance.
  std::string native_integer;
  std::string native_predicate;
  // Exact immutable root storage only; fresh region/macro values drop facts.
  std::string parsed_members;
  std::string parsed_count;
  // Optional direct call index: native scalar is usable only when present.
  std::string native_integer_present;
};
KnownKind MergeKind(const Value &a, const Value &b) {
  return a.known == b.known ? a.known : KnownKind::Unknown;
}
enum class OutputRole { Text, Native };

struct BufferBuilder {
  std::string buffer, used;
};

struct State {
  OutputRole output_role = OutputRole::Text;
  std::map<std::string, Value> locals;
  std::map<std::string, Value> module_locals;
  std::set<std::string> defined_macros;
  bool module_frame = true;
  bool selector_output = true;
  // Static identities never become JSON values. Only their presence and fields
  // flow through structured control flow; ordinary loop locals remain scoped.
  struct Namespace {
    std::string present;
    int known_present = 0;
    // Binding-discovery fact only. Runtime loop-carried presence intentionally
    // becomes unknown even when a source constructor guarantees presence; its
    // dead JSON fallback is not an external source binding.
    bool may_read_external_fallback = true;
    std::map<std::string, Value> fields;
  };
  std::map<std::string, size_t> bindings;
  std::map<size_t, Namespace> namespaces;
  BufferBuilder output;
  // Immutable pieces and the already checked logical extent including them.
  std::vector<std::string> output_pieces;
  std::string queued_extent;
  // Selector results travel as scalars; captured and macro output stays text.
  std::string pair_first, pair_second, pair_count;
};
struct Loop {
  Value sequence;
  std::string position;
  std::string count;
  bool filtered = false;
  // Present only for an immediate range iterable, never a JSON range value.
  std::string range_start;
  std::string range_step;
  // Parsed once for a proven immutable list, scoped to this loop invocation.
  std::string members;
};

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

enum class LoweringProduct { Renderer, IntegerPair, Recipe, CompactDecision };

class Lowering {
public:
  Lowering(std::string_view source, Diagnostic *diagnostic,
           LoweringProduct product = LoweringProduct::Renderer,
           std::string_view symbol_suffix = {},
           std::string_view entrypoint = {},
           std::string_view symbol_prefix = {},
           const AdaptationWorkerBindings *workers = nullptr,
           const CompactDecisionProgram *decisions = nullptr,
           const CompletionWorkerBindings *completion = nullptr)
      : source_(source), diagnostic_(diagnostic),
        selector_(product == LoweringProduct::IntegerPair ||
                  product == LoweringProduct::CompactDecision),
        product_(product), symbol_suffix_(symbol_suffix),
        pair_entrypoint_(entrypoint), pair_symbol_prefix_(symbol_prefix),
        worker_bindings_(workers), completion_bindings_(completion),
        decisions_(decisions) {}

  bool Run(const Template &ast, GeneratedTemplate *out,
           const MacroAnalysis *source_macros = nullptr) {
    State state;
    if (worker_bindings_) {
      std::set<std::string> unique;
      for (const auto &name : worker_bindings_->names)
        if (name.empty() || !unique.insert(name).second) {
          Fail(0, "adaptation worker bindings must be distinct nonempty names");
          return false;
        }
    }
    MacroAnalysis local_macros;
    if (!source_macros) {
      local_macros = AnalyzeMacros(ast.body);
      source_macros = &local_macros;
    }
    for (const auto *node : source_macros->declarations) {
      if (node == source_macros->unsupported_macro || Reserved(node->text)) {
        Fail(node->offset, "macros require unique module-level names");
        return false;
      }
      for (const auto &parameter : node->parameters)
        if (Reserved(parameter))
          Fail(node->offset, "reserved macro parameter: " + parameter);
      if (failed_)
        return false;
    }
    macros_ = source_macros->definitions;
    for (const auto &[name, node] : macros_) {
      for (const auto &parameter : node->parameters)
        if (macros_.count(parameter))
          Fail(node->offset,
               "macro parameters cannot shadow statically resolved macros");
      macro_calls_.try_emplace(name);
    }
    if (failed_)
      return false;
    for (const auto &site : source_macros->macro_calls)
      macro_calls_.at(site.owner->text).insert(site.expression->args[0].text);
    GatherNamespaces(ast.body);
    DiscoverClosedRegions(ast.body);
    for (const auto &[name, node] : macros_)
      DiscoverClosedRegions(node->body, node->parameters);
    GatherModule(ast.body);
    for (const auto &[name, node] : macros_)
      AnalyzeCaptures(name);
    CloseCaptures();
    if (failed_)
      return false;
    const std::string entrypoint = EntryPoint();
    Line(
        "func.def public @" + entrypoint + "(%environment: buffer" +
        (worker_bindings_
             ? ", %message: buffer, %message_index: i64, %call: buffer, %call_index: i64, %has_call: i1"
         : completion_bindings_
             ? ", %content: buffer, %reasoning: buffer, %formatted_tools: buffer"
             : "") +
        ") -> (" + (selector_ ? "i64, i64" : "buffer") + ") {");
    ++indent_;
    BeginFunctionOperands();
    environment_ = {"%environment", I64(2), KnownKind::Mapping};
    // The explicit environment ABI is a JSON object, not an arbitrary JSON
    // scalar/container whose missing fields would accidentally look Undefined.
    declarations_["members"] =
        "func.decl import(\"json\") @members(%value: buffer) -> (buffer, i32, i64)";
    const auto records = Fresh(), type = Fresh(), count = Fresh();
    Line(
        records + ", " + type + ", " + count +
        " = func.call @members(%environment) : (buffer) -> (buffer, i32, i64)");
    const auto object = Fresh(), is_object = Fresh();
    Line(object + " = scalar.constant 2 : i32");
    Line(is_object + " = scalar.cmpi eq, " + type + ", " + object + " : i32");
    Require(is_object, Literal("template environment must be a JSON object"));
    environment_.parsed_members = records;
    environment_.parsed_count = count;
    if (worker_bindings_) {
      BindWorker(0, "%message");
      BindWorker(1, "%message_index");
      BindWorker(2, "%call", "%has_call");
      BindWorker(3, "%call_index", "%has_call");
    }
    if (completion_bindings_) {
      const auto has_tools = BufferPresent("%formatted_tools");
      const auto has_content = BufferPresent("%content");
      const auto null_content = Fresh();
      Line(null_content + " = scalar.andi " + Not(has_content) + ", " +
           has_tools + " : i1");
      const auto content_kind = Fresh();
      Line(content_kind + " = scf.select " + null_content + ", " + I64(6) +
           ", " + I64(0) + " : i64");
      const auto content_data = Fresh();
      Line(content_data + " = scf.select " + null_content + ", " + Literal("") +
           ", %content : buffer");
      completion_fields_["content"] = {content_data, content_kind};
      BindCompletionOptional("reasoning_content", "%reasoning",
                             BufferPresent("%reasoning"));
      BindCompletionOptional("tool_calls", "%formatted_tools", has_tools);
      worker_values_[completion_bindings_->formatted_tools_name] = {
          "%formatted_tools", I64(0), KnownKind::String};
    }
    if (selector_ && NativeOutput(ast.body, !decisions_))
      state.output_role = OutputRole::Native;
    else
      StartOutput(state);
    for (size_t id = 0; id < namespace_nodes_.size(); ++id) {
      auto &object = state.namespaces[id];
      object.present = Bool(false);
      for (const auto &field : namespace_fields_.at(id))
        object.fields[field] = Undefined();
    }
    if (!macros_.empty())
      for (const auto &name : module_names_)
        state.module_locals[name] = External(name, false, 0);
    if (selector_ && !decisions_) {
      state.pair_first = state.pair_second = state.pair_count = I64(0);
    }
    if (decisions_)
      state.selector_output = false;
    EmitNodes(ast.body, state);
    if (failed_)
      return false;
    if (decisions_) {
      EmitCompactDecision(state);
    } else if (selector_) {
      Require(Compare("eq", state.pair_count, I64(1)),
              Literal("selector must emit exactly one integer pair"));
      Line("func.return " + state.pair_first + ", " + state.pair_second +
           " : i64, i64");
    } else {
      FlushOutput(state);
      Line("func.return " + FinishBuffer(state.output) + " : buffer");
    }
    --indent_;
    Line("}");
    FinishFunctionOperands();
    GeneratedTemplate result;
    result.source = decision_table_;
    if (!macros_.empty()) {
      std::ostringstream entry_body;
      body_.swap(entry_body);
      auto entry_literals = std::move(literals_);
      literals_.clear();
      auto entry_external_values = std::move(external_values_);
      external_values_.clear();
      const auto entry_next = next_;
      next_ = 0;
      canonical_macros_ = true;
      for (const auto &[name, node] : macros_)
        EmitMacro(*node);
      canonical_macros_ = false;
      GeneratedMacroFragment fragment;
      fragment.prefix = SymbolPrefix();
      fragment.identity = MacroIdentity();
      for (const auto &[name, node] : macros_)
        fragment.symbols.push_back("macro." + name);
      for (const auto &[bytes, name] : literals_) {
        internal::AppendBufferLiteral(name, bytes, &fragment.source);
        fragment.symbols.push_back(name.substr(kMacroPrefix.size()));
      }
      fragment.source += body_.str();
      body_.swap(entry_body);
      literals_ = std::move(entry_literals);
      external_values_ = std::move(entry_external_values);
      next_ = entry_next;
      result.macro_fragments.push_back(std::move(fragment));
    }
    if (failed_)
      return false;
    for (const auto &[bytes, name] : literals_) {
      GeneratedLiteral literal{name, bytes, {}};
      internal::AppendBufferLiteral(name, bytes, &literal.declaration);
      result.source += literal.declaration;
      result.literals.push_back(std::move(literal));
    }
    for (const auto &[name, declaration] : declarations_)
      result.source += declaration + "\n";
    result.source += body_.str();
    for (const auto &fragment : result.macro_fragments)
      result.source += FragmentSource(fragment);
    result.entrypoint = entrypoint;
    if (worker_bindings_)
      result.adaptation_workers = worker_bindings_->names;
    if (completion_bindings_)
      result.completion_workers = {completion_bindings_->assistant_name,
                                   completion_bindings_->formatted_tools_name};
    result.helper_requirements = {"lib/text/common/strings.loom",
                                  "lib/text/common/json.loom",
                                  "lib/text/common/jinja.loom"};
    if (uses_casing_ || uses_collections_) {
      result.helper_requirements.push_back(
          "lib/text/common/unicode_case_data.loom");
      result.helper_requirements.push_back("lib/text/common/unicode_case.loom");
    }
    if (uses_collections_)
      result.helper_requirements.push_back(
          "lib/text/common/unicode_collections.loom");
    auto pending = called_macros_;
    std::set<std::string> visited;
    while (!pending.empty()) {
      const auto name = *pending.begin();
      pending.erase(pending.begin());
      if (!visited.insert(name).second)
        continue;
      external_bindings_.insert(macro_external_bindings_[name].begin(),
                                macro_external_bindings_[name].end());
      protected_bindings_.insert(macro_protected_bindings_[name].begin(),
                                 macro_protected_bindings_[name].end());
      pending.insert(macro_calls_[name].begin(), macro_calls_[name].end());
    }
    result.external_bindings.assign(external_bindings_.begin(),
                                    external_bindings_.end());
    result.protected_bindings.assign(protected_bindings_.begin(),
                                     protected_bindings_.end());
    *out = std::move(result);
    return true;
  }

private:
  void EmitCompactDecision(State &state) {
    auto bits = I64(0);
    for (size_t feature = 0; feature < decisions_->predicates.size();
         ++feature) {
      const auto &predicate = decisions_->predicates[feature];
      std::string bit;
      if (predicate.kind == Expr::Kind::Boolean) {
        bit = I64(predicate.text == "true" || predicate.text == "True" ? 1 : 0);
      } else {
        const auto truth = Condition(predicate, state);
        // Only prior whole feature roots enter this map. Their SSA values
        // dominate later lazy regions, and the analyzer proved stable inputs.
        decision_facts_.push_back({&predicate, truth});
        bit = Fresh();
        Line(bit + " = scalar.extui " + truth + " : i1 to i64");
      }
      if (feature) {
        const auto weight = I64(int64_t{1} << feature), weighted = Fresh();
        Line(weighted + " = scalar.muli " + bit + ", " + weight + " : i64");
        bit = weighted;
      }
      const auto combined = Fresh();
      Line(combined + " = scalar.addi " + bits + ", " + bit + " : i64");
      bits = combined;
    }
    decision_facts_.clear();
    std::string bytes;
    for (const auto selection : decisions_->selections)
      for (unsigned shift = 0; shift < 64; shift += 8)
        bytes += static_cast<char>(static_cast<uint64_t>(selection) >> shift);
    const auto symbol = SymbolPrefix() + "decisions";
    decision_table_ = "global.rodata.def @" + symbol + " = align(8) bytes(\"" +
                      internal::HexBytes(bytes) + "\")\n";
    const auto table = Fresh(), view = Fresh(), zero = Fresh();
    Line(table + " = global.load @" + symbol + " : buffer");
    Line(zero + " = index.constant 0 : offset");
    Line(view + " = buffer.view " + table + "[" + zero +
         "] : buffer -> view<8xi64>");
    const auto index = Fresh(), bounded = Fresh(), selected = Fresh();
    Line(index + " = index.cast " + bits + " : i64 to index");
    // Three i1 values weighted by 1,2,4 prove this exact finite domain.
    Line(bounded + " = index.assume " + index + " [range(" + index +
         ", 0, 7)] : index");
    Line(selected + " = view.load " + view + "[" + bounded +
         "] : view<8xi64> -> i64");
    const auto mode = I64(0);
    Line("func.return " + selected + ", " + mode + " : i64, i64");
  }
  void RecordExternal(const std::string &name) {
    if (in_macro_)
      macro_external_bindings_[current_macro_].insert(name);
    else
      external_bindings_.insert(name);
  }
  void RecordProtected(const std::string &name) {
    if (in_macro_)
      macro_protected_bindings_[current_macro_].insert(name);
    else
      protected_bindings_.insert(name);
  }
  void UseExternal(const Value &value) {
    const auto found = external_values_.find(
        value.data.empty() ? value.native_integer : value.data);
    if (found != external_values_.end())
      RecordExternal(found->second);
  }
  Value External(const std::string &name, bool used, size_t offset) {
    if (WorkerIndex(name) != 4 && !worker_values_.count(name)) {
      Fail(offset, "missing adaptation worker capture: " + name);
      return Undefined();
    }
    auto value = worker_values_.count(name) ? worker_values_.at(name)
                                            : Get(environment_, Literal(name));
    external_values_[value.data.empty() ? value.native_integer : value.data] =
        name;
    if (used)
      RecordExternal(name);
    return value;
  }
  size_t WorkerIndex(const std::string &name) const {
    if (!worker_bindings_)
      return 4;
    const auto &names = worker_bindings_->names;
    return std::find(names.begin(), names.end(), name) - names.begin();
  }
  void BindWorker(size_t role, const std::string &value,
                  const std::string &present = {}) {
    Value bound;
    if (role == 0)
      bound = {value, I64(2), KnownKind::Mapping};
    else if (role == 1)
      bound = Integer(value);
    else {
      const auto yes = I64(role == 2 ? 2 : 1), no = I64(7), kind = Fresh();
      Line(kind + " = scf.select " + present + ", " + yes + ", " + no +
           " : i64");
      bound = {role == 2 ? value : std::string{}, kind};
      if (role == 2) {
        const auto data = Fresh(), empty = Literal("");
        Line(data + " = scf.select " + present + ", " + value + ", " + empty +
             " : buffer");
        bound.data = data;
      }
      if (role == 3) {
        bound.native_integer = value;
        bound.native_integer_present = present;
      }
    }
    worker_values_[worker_bindings_->names[role]] = std::move(bound);
  }

  std::string BufferPresent(const std::string &buffer) {
    const auto length = Fresh(), zero = Fresh(), present = Fresh();
    Line(length + " = buffer.length " + buffer);
    Line(zero + " = index.constant 0 : offset");
    Line(present + " = index.cmp ne, " + length + ", " + zero + " : offset");
    return present;
  }
  void BindCompletionOptional(const std::string &field,
                              const std::string &buffer,
                              const std::string &present) {
    const auto kind = Fresh();
    Line(kind + " = scf.select " + present + ", " + I64(0) + ", " + I64(7) +
         " : i64");
    completion_fields_[field] = {buffer, kind};
  }
  Value CompletionField(const std::string &field) {
    const auto found = completion_fields_.find(field);
    return found == completion_fields_.end() ? Undefined() : found->second;
  }
  bool CompletionRoot(const Expr &e) const {
    return completion_bindings_ && !in_macro_ && e.kind == Expr::Kind::Name &&
           e.text == completion_bindings_->assistant_name;
  }

  std::string EntryPoint() const {
    switch (product_) {
    case LoweringProduct::Renderer:
      return "jinja.evaluate";
    case LoweringProduct::IntegerPair:
    case LoweringProduct::CompactDecision:
      return pair_entrypoint_;
    case LoweringProduct::Recipe:
      return "jinja.render_format_recipe" + symbol_suffix_;
    }
    return "";
  }
  std::string SymbolPrefix() const {
    if (canonical_macros_)
      return std::string(kMacroPrefix);
    switch (product_) {
    case LoweringProduct::Renderer:
      return "jinja.";
    case LoweringProduct::IntegerPair:
    case LoweringProduct::CompactDecision:
      return pair_symbol_prefix_;
    case LoweringProduct::Recipe:
      return "jinja.recipe" + symbol_suffix_ + ".";
    }
    return "";
  }
  std::string Fresh() { return "%j" + std::to_string(next_++); }
  void Line(const std::string &line) {
    body_ << std::string(indent_ * 2, ' ') << line << '\n';
  }
  // Lower each arm once before choosing its namespace result signature.
  // Buffered instructions remain inside that arm in the generated program.
  template <typename Emit> std::string CaptureBranch(Emit emit) {
    std::ostringstream outer;
    body_.swap(outer);
    auto incoming_lookups = nested_lookups_;
    ++indent_;
    emit();
    --indent_;
    nested_lookups_ = std::move(incoming_lookups);
    auto result = body_.str();
    body_.swap(outer);
    return result;
  }
  void Fail(size_t offset, const std::string &message) {
    if (!failed_ && diagnostic_) {
      diagnostic_->offset = std::min(offset, source_.size());
      diagnostic_->message = message;
    }
    failed_ = true;
  }
  // Pure operands are owned by one actual function, including each macro.
  // Captured regions keep this frame so its entry prelude dominates every use.
  void BeginFunctionOperands() {
    nested_lookups_.clear();
    function_operands_ = {};
    function_operands_.insertion = static_cast<size_t>(body_.tellp());
    function_operands_.indent = indent_;
  }
  void FinishFunctionOperands() {
    auto source = body_.str();
    source.insert(function_operands_.insertion, function_operands_.prelude);
    body_.str(source);
    body_.seekp(0, std::ios_base::end);
    function_operands_ = {};
  }
  void OperandLine(const std::string &line) {
    function_operands_.prelude +=
        std::string(function_operands_.indent * 2, ' ') + line + "\n";
  }
  std::string I64(int64_t value) {
    auto &operands = function_operands_.integers;
    const auto found = operands.find(value);
    if (found != operands.end())
      return found->second;
    const auto name = Fresh();
    OperandLine(name + " = scalar.constant " + std::to_string(value) +
                " : i64");
    operands.emplace(value, name);
    return name;
  }
  std::string Bool(bool value) {
    auto &operands = function_operands_.booleans;
    const auto found = operands.find(value);
    if (found != operands.end())
      return found->second;
    const auto name = Fresh();
    OperandLine(name + " = scalar.constant " + (value ? "true" : "false") +
                " : i1");
    operands.emplace(value, name);
    return name;
  }
  std::string Literal(std::string_view bytes) {
    auto found = literals_.find(std::string(bytes));
    if (found == literals_.end()) {
      const auto name = std::string(SymbolPrefix()) +
                        (in_macro_ ? "macro_literal." : "literal.") +
                        std::to_string(literals_.size());
      found = literals_.emplace(std::string(bytes), name).first;
    }
    auto &operands = function_operands_.literals;
    const auto loaded = operands.find(found->second);
    if (loaded != operands.end())
      return loaded->second;
    const auto name = Fresh();
    OperandLine(name + " = global.load @" + found->second + " : buffer");
    operands.emplace(found->second, name);
    return name;
  }
  Value Undefined() { return {Literal(""), I64(7), KnownKind::Undefined}; }
  Value String(std::string_view text) {
    return {Literal(text), I64(0), KnownKind::String};
  }
  Value Boolean(std::string condition) {
    const auto yes = I64(4), no = I64(5), kind = Fresh();
    Line(kind + " = scf.select " + condition + ", " + yes + ", " + no +
         " : i64");
    return {Literal(""), kind, KnownKind::Boolean, false, {}, condition};
  }
  Value Integer(const std::string &scalar) {
    return {{}, I64(1), KnownKind::Integer, false, scalar};
  }
  Value IntegerLiteral(std::string_view text) {
    int64_t scalar = 0;
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), scalar);
    // Preserve arbitrary JSON integer text, but only use the scalar fast path
    // when the literal is representable. Huge sequence keys are simply missing,
    // like identical keys loaded dynamically from the explicit environment.
    const auto known =
        parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size()
            ? KnownKind::Integer
            : KnownKind::Unknown;
    return {Literal(text), I64(1), known, false,
            known == KnownKind::Integer ? I64(scalar) : std::string{}};
  }
  std::string FloatingSpelling(std::string_view text, size_t offset) {
    double value = 0;
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || !std::isfinite(value)) {
      Fail(offset, "floating literal must be finite binary64");
      return {};
    }
    // Python repr uses fixed notation in [1e-4,1e16), and always retains
    // floating identity for integral values, including signed zero.
    const auto magnitude = std::abs(value);
    const auto style = magnitude == 0 || (magnitude >= 1e-4 && magnitude < 1e16)
                           ? std::chars_format::fixed
                           : std::chars_format::scientific;
    char bytes[512];
    const auto formatted =
        std::to_chars(bytes, bytes + sizeof(bytes), value, style);
    if (formatted.ec != std::errc{}) {
      Fail(offset, "cannot format finite floating literal");
      return {};
    }
    std::string spelling(bytes, formatted.ptr);
    if (spelling.find_first_of(".eE") == std::string::npos)
      spelling += ".0";
    return spelling;
  }
  Value FloatingLiteral(std::string_view text, size_t offset) {
    const auto spelling = FloatingSpelling(text, offset);
    if (spelling.empty())
      return Undefined();
    return {Literal(spelling), I64(1), KnownKind::Floating};
  }
  std::string Call(const std::string &name,
                   const std::vector<std::string> &arguments,
                   const std::vector<std::string> &types,
                   const std::string &result_type) {
    Declare(name, types, {result_type});
    const auto value = Fresh();
    Line(value + " = func.call @" + name + "(" + Join(arguments) + ") : (" +
         Join(types) + ") -> (" + result_type + ")");
    return value;
  }
  Value Pair(const std::string &name, const std::vector<std::string> &arguments,
             const std::vector<std::string> &types) {
    Declare(name, types, {"buffer", "i64"});
    Value result{Fresh(), Fresh()};
    Line(result.data + ", " + result.kind + " = func.call @" + name + "(" +
         Join(arguments) + ") : (" + Join(types) + ") -> (buffer, i64)");
    return result;
  }
  void SetKnownResultKind(Value &value, KnownKind known) {
    value.known = known;
    // Successful typed producers already establish these facts. Keep their
    // calls and validation, but expose the result tag without another helper
    // summary/branch propagation. Boolean has two tags; Unknown stays dynamic.
    switch (known) {
    case KnownKind::String:
      value.kind = I64(0);
      break;
    case KnownKind::Integer:
      value.kind = I64(1);
      break;
    case KnownKind::List:
    case KnownKind::Tuple:
      value.kind = I64(3);
      break;
    default:
      break;
    }
  }
  static std::string Join(const std::vector<std::string> &values) {
    std::string result;
    for (const auto &value : values) {
      if (!result.empty())
        result += ", ";
      result += value;
    }
    return result;
  }
  void Declare(const std::string &name, const std::vector<std::string> &types,
               const std::vector<std::string> &results) {
    std::vector<std::string> arguments;
    for (size_t i = 0; i < types.size(); ++i)
      arguments.push_back("%a" + std::to_string(i) + ": " + types[i]);
    declarations_[name] = "func.decl @" + name + "(" + Join(arguments) +
                          ") -> (" + Join(results) + ")";
  }
  // Materialize at the consumer, never memoizing a region-local SSA name into
  // a Value that may also be used by a sibling branch.
  std::string Data(const Value &value) {
    if (!value.data.empty())
      return value.data;
    if (value.native_integer_present.empty())
      return Call("jinja.integer", {value.native_integer}, {"i64"}, "buffer");
    const auto result = Fresh();
    Line(result + " = scf.if " + value.native_integer_present +
         " -> (buffer) {");
    ++indent_;
    const auto text =
        Call("jinja.integer", {value.native_integer}, {"i64"}, "buffer");
    Line("scf.yield " + text + " : buffer");
    --indent_;
    Line("} else {");
    ++indent_;
    const auto empty = Literal("");
    Line("scf.yield " + empty + " : buffer");
    --indent_;
    Line("}");
    return result;
  }
  std::string Truth(Value value) {
    if (!value.native_predicate.empty())
      return value.native_predicate;
    if (!value.native_integer.empty()) {
      const auto nonzero = Compare("ne", value.native_integer, I64(0));
      if (value.native_integer_present.empty())
        return nonzero;
      const auto truth = Fresh();
      Line(truth + " = scalar.andi " + value.native_integer_present + ", " +
           nonzero + " : i1");
      return truth;
    }
    // Value joins retain the proven Boolean tag even when their branch-local
    // native predicates cannot escape. Read the dominating merged tag directly.
    if (value.known == KnownKind::Boolean)
      return Compare("eq", value.kind, I64(4));
    return Call("jinja.truth", {Data(value), value.kind}, {"buffer", "i64"},
                "i1");
  }
  std::string ToString(Value value) {
    if (value.known == KnownKind::String)
      return value.data;
    return Call("jinja.string", {Data(value), value.kind}, {"buffer", "i64"},
                "buffer");
  }
  std::string ToInteger(Value value) {
    if (!value.native_integer.empty()) {
      if (!value.native_integer_present.empty())
        Require(value.native_integer_present,
                Literal("cannot convert Undefined to integer"));
      return value.native_integer;
    }
    return Call("jinja.tointeger", {Data(value), value.kind}, {"buffer", "i64"},
                "i64");
  }
  std::string Concat(const std::string &left, const std::string &right) {
    return Call("jinja.join", {left, right}, {"buffer", "buffer"}, "buffer");
  }
  // Prove the actual AST has no observable main text. Captures and macros
  // own independent string frames; direct lowerer callers receive the same
  // conservative check as analyzed products. Even whitespace keeps text mode.
  static bool NativeOutput(const std::vector<Node> &nodes, bool pairs) {
    for (const auto &node : nodes) {
      switch (node.kind) {
      case Node::Kind::Text:
        if (!node.text.empty())
          return false;
        break;
      case Node::Kind::Output: {
        const auto &expr = node.expression;
        const bool raises = expr.kind == Expr::Kind::Call &&
                            !expr.args.empty() &&
                            expr.args[0].kind == Expr::Kind::Name &&
                            expr.args[0].text == "raise_exception";
        if (raises)
          break;
        if (!pairs || expr.kind != Expr::Kind::List || expr.args.size() != 2)
          return false;
        for (const auto &value : expr.args) {
          int64_t scalar = 0;
          const auto parsed = std::from_chars(
              value.text.data(), value.text.data() + value.text.size(), scalar);
          if (value.kind != Expr::Kind::Integer || parsed.ec != std::errc{} ||
              parsed.ptr != value.text.data() + value.text.size())
            return false;
        }
        break;
      }
      case Node::Kind::If:
      case Node::Kind::Generation:
        if (!NativeOutput(node.body, pairs) ||
            !NativeOutput(node.otherwise, pairs))
          return false;
        break;
      case Node::Kind::For:
        if (!NativeOutput(node.body, false) ||
            !NativeOutput(node.otherwise, false))
          return false;
        break;
      case Node::Kind::Set:
      case Node::Kind::Capture:
      case Node::Kind::Macro:
        break;
      }
    }
    return true;
  }
  static bool TextOutput(const State &state) {
    return state.output_role == OutputRole::Text;
  }
  static std::string ResultAssignment(const std::vector<std::string> &outputs) {
    return outputs.empty() ? "" : Join(outputs) + " = ";
  }
  void OutputValues(const State &state, std::vector<std::string> *values,
                    std::vector<std::string> *types) {
    if (TextOutput(state)) {
      values->push_back(state.output.buffer);
      values->push_back(state.output.used);
      types->push_back("buffer");
      types->push_back("offset");
    }
  }
  void EmitYield(const std::vector<std::string> &values,
                 const std::vector<std::string> &types) {
    Line(values.empty() ? "scf.yield"
                        : "scf.yield " + Join(values) + " : " + Join(types));
  }
  void SetOutput(State &state, BufferBuilder output) {
    state.output = std::move(output);
    state.output_pieces.clear();
    state.queued_extent.clear();
  }
  BufferBuilder EmptyBuffer() {
    const auto zero = Fresh();
    Line(zero + " = index.constant 0 : offset");
    return {Literal(""), zero};
  }
  void StartOutput(State &state) {
    state.output_role = OutputRole::Text;
    SetOutput(state, EmptyBuffer());
  }
  std::string OffsetAsI64(const std::string &offset) {
    const auto result = Fresh();
    Line(result + " = index.cast " + offset + " : offset to i64");
    return result;
  }
  std::string BufferLength(const std::string &buffer) {
    const auto length = Fresh();
    Line(length + " = buffer.length " + buffer);
    return OffsetAsI64(length);
  }
  BufferBuilder BufferCall(const std::string &name,
                           const std::vector<std::string> &arguments,
                           const std::vector<std::string> &types) {
    Declare(name, types, {"buffer", "offset"});
    BufferBuilder result{Fresh(), Fresh()};
    Line(result.buffer + ", " + result.used + " = func.call @" + name + "(" +
         Join(arguments) + ") : (" + Join(types) + ") -> (buffer, offset)");
    return result;
  }
  BufferBuilder AppendBuffer(const BufferBuilder &output,
                             const std::string &piece) {
    return BufferCall("jinja.buf_append", {output.buffer, output.used, piece},
                      {"buffer", "offset", "buffer"});
  }
  std::string FinishBuffer(const BufferBuilder &output) {
    return Call("jinja.buf_finish", {output.buffer, output.used},
                {"buffer", "offset"}, "buffer");
  }
  void FlushOutput(State &state) {
    if (state.output_pieces.empty())
      return;
    std::vector<std::string> arguments{state.output.buffer, state.output.used,
                                       state.queued_extent};
    arguments.insert(arguments.end(), state.output_pieces.begin(),
                     state.output_pieces.end());
    while (arguments.size() < 10)
      arguments.push_back(Literal(""));
    SetOutput(state,
              BufferCall("jinja.buf_append8", arguments,
                         {"buffer", "offset", "i64", "buffer", "buffer",
                          "buffer", "buffer", "buffer", "buffer", "buffer"}));
  }
  void AppendOutput(State &state, const std::string &piece) {
    if (state.output_pieces.empty())
      state.queued_extent = OffsetAsI64(state.output.used);
    // The extent of each addition must be checked before evaluating the next
    // source expression, including text that a selector eventually discards.
    state.queued_extent =
        Call("jinja.concat_extent", {state.queued_extent, BufferLength(piece)},
             {"i64", "i64"}, "i64");
    state.output_pieces.push_back(piece);
    if (state.output_pieces.size() == 7)
      FlushOutput(state);
  }
  std::string Compare(const std::string &predicate, const std::string &a,
                      const std::string &b) {
    const auto result = Fresh();
    Line(result + " = scalar.cmpi " + predicate + ", " + a + ", " + b +
         " : i64");
    return result;
  }
  std::string Not(const std::string &condition) {
    const auto no = Bool(false), result = Fresh();
    Line(result + " = scalar.cmpi eq, " + condition + ", " + no + " : i1");
    return result;
  }
  Value Get(Value subject, const std::string &key, bool used = true) {
    if (used)
      UseExternal(subject);
    if (!subject.parsed_members.empty())
      return TupleResult(Pair("jinja.get_members",
                              {Data(subject), subject.parsed_members,
                               subject.parsed_count, key},
                              {"buffer", "buffer", "i64", "buffer"}),
                         subject);
    const auto data = Data(subject);
    const auto identity = std::make_tuple(data, subject.kind, key);
    const auto found = nested_lookups_.find(identity);
    if (found != nested_lookups_.end())
      return TupleResult(found->second, subject);
    // Buffers/tags are immutable SSA values. Keep the first checked lookup in
    // place and reuse only its decoded pair in this dominating region.
    const auto result = Pair("jinja.get", {data, subject.kind, key},
                             {"buffer", "i64", "buffer"});
    nested_lookups_.emplace(identity, result);
    return TupleResult(result, subject);
  }
  static Value TupleResult(Value result, const Value &source) {
    result.tuple_data = source.tuple_data;
    return result;
  }
  void Require(const std::string &condition, const std::string &diagnostic) {
    declarations_["require"] =
        "func.decl import(\"input\") @require(%condition: i32, %diagnostic: buffer)";
    const auto yes = Fresh(), no = Fresh(), condition32 = Fresh();
    Line(yes + " = scalar.constant 1 : i32");
    Line(no + " = scalar.constant 0 : i32");
    Line(condition32 + " = scf.select " + condition + ", " + yes + ", " + no +
         " : i32");
    Line("func.call @require(" + condition32 + ", " + diagnostic +
         ") : (i32, buffer)");
  }
  static bool Reserved(const std::string &name) {
    return name == "loop" || name == "namespace" || name == "raise_exception" ||
           name == "strftime_now" || name == "range";
  }
  void GatherModule(const std::vector<Node> &nodes) {
    for (const auto &node : nodes) {
      if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
          node.text.find('.') == std::string::npos) {
        module_names_.insert(node.text);
        if (Constructor(node) && !closed_region_constructors_.count(&node)) {
          const auto [it, inserted] =
              module_bindings_.emplace(node.text, NamespaceId(node));
          if (!inserted && !macros_.empty())
            Fail(
                node.offset,
                "multiple module namespace identities cannot be captured by macros");
        } else if (node.expression.kind == Expr::Kind::Name &&
                   module_bindings_.count(node.expression.text)) {
          module_bindings_[node.text] =
              module_bindings_.at(node.expression.text);
        }
      }
      if (node.kind == Node::Kind::If) {
        GatherModule(node.body);
        GatherModule(node.otherwise);
      }
    }
  }
  void Calls(const Expr &expr, std::set<std::string> *calls) {
    VisitSyntax(expr, [&](const Expr &value) {
      if (value.kind == Expr::Kind::Call && !value.args.empty() &&
          value.args[0].kind == Expr::Kind::Name &&
          macros_.count(value.args[0].text))
        calls->insert(value.args[0].text);
    });
  }
  void ReferencedNames(const Expr &expr, std::set<std::string> *names) {
    if (expr.kind == Expr::Kind::Name)
      names->insert(expr.text);
    const size_t first = expr.kind == Expr::Kind::Call && !expr.args.empty() &&
                                 expr.args[0].kind == Expr::Kind::Name &&
                                 expr.args[0].text == "range"
                             ? 1
                             : 0;
    for (size_t i = first; i < expr.args.size(); ++i)
      ReferencedNames(expr.args[i], names);
  }
  // This is a lexical eligibility query, not namespace value analysis. A bare
  // root could escape through an alias or JSON value, so only direct fields and
  // defined tests can observe a proved local constructor.
  static bool ClosedRootExpression(const Expr &expr, const std::string &root,
                                   bool constructed) {
    switch (expr.kind) {
    case Expr::Kind::Name:
    case Expr::Kind::String:
    case Expr::Kind::Integer:
    case Expr::Kind::Floating:
    case Expr::Kind::Boolean:
    case Expr::Kind::None:
    case Expr::Kind::Undefined:
    case Expr::Kind::Unary:
    case Expr::Kind::Binary:
    case Expr::Kind::Conditional:
    case Expr::Kind::GetItem:
    case Expr::Kind::GetAttr:
    case Expr::Kind::Slice:
    case Expr::Kind::Call:
    case Expr::Kind::Filter:
    case Expr::Kind::Test:
    case Expr::Kind::List:
    case Expr::Kind::Tuple:
    case Expr::Kind::Dict:
      break;
    default:
      return false;
    }
    if (expr.kind == Expr::Kind::Name && expr.text == root)
      return false;
    if (((expr.kind == Expr::Kind::GetAttr) ||
         (expr.kind == Expr::Kind::Test &&
          (expr.text == "defined" || expr.text == "undefined"))) &&
        expr.args.size() == 1 && expr.args[0].kind == Expr::Kind::Name &&
        expr.args[0].text == root)
      return constructed;
    for (const auto &arg : expr.args)
      if (!ClosedRootExpression(arg, root, constructed))
        return false;
    return true;
  }
  static bool LoopBindsRoot(const Node &node, const std::string &root) {
    if (node.kind != Node::Kind::For)
      return false;
    const auto comma = node.text.find(',');
    return node.text.substr(0, comma) == root ||
           (comma != std::string::npos && node.text.substr(comma + 1) == root);
  }
  static bool ClosedRootNodes(const std::vector<Node> &nodes,
                              const std::string &root, const Node *constructor,
                              bool *constructed) {
    for (const auto &node : nodes) {
      if (!ClosedRootExpression(node.expression, root, *constructed))
        return false;
      if (node.predicate &&
          !ClosedRootExpression(*node.predicate, root, *constructed))
        return false;
      switch (node.kind) {
      case Node::Kind::Text:
      case Node::Kind::Output:
        break;
      case Node::Kind::Set: {
        if (node.text == root) {
          if (!Constructor(node) || &node != constructor)
            return false;
          *constructed = true;
        } else if (node.text.substr(0, node.text.find('.')) == root &&
                   !*constructed) {
          return false;
        }
        break;
      }
      case Node::Kind::If: {
        bool yes = *constructed, no = *constructed;
        if (!ClosedRootNodes(node.body, root, constructor, &yes) ||
            !ClosedRootNodes(node.otherwise, root, constructor, &no))
          return false;
        *constructed = yes && no;
        break;
      }
      case Node::Kind::For:
      case Node::Kind::Generation: {
        if (LoopBindsRoot(node, root))
          return false;
        bool body = *constructed, otherwise = *constructed;
        if (!ClosedRootNodes(node.body, root, constructor, &body) ||
            !ClosedRootNodes(node.otherwise, root, constructor, &otherwise))
          return false;
        // Neither a zero-iteration loop nor a nested lexical frame establishes
        // a constructor in the enclosing frame.
        break;
      }
      default:
        // New executable syntax must compose its real scope here explicitly.
        return false;
      }
    }
    return true;
  }
  static void LocalConstructors(
      const std::vector<Node> &nodes,
      std::map<std::string, std::vector<const Node *>> *constructors) {
    for (const auto &node : nodes) {
      if (Constructor(node))
        (*constructors)[node.text].push_back(&node);
      LocalConstructors(node.body, constructors);
      LocalConstructors(node.otherwise, constructors);
    }
  }
  static std::set<std::string> ClosedLocalRoots(const Node &macro) {
    std::map<std::string, std::vector<const Node *>> constructors;
    LocalConstructors(macro.body, &constructors);
    std::set<std::string> roots;
    for (const auto &[root, sites] : constructors) {
      if (sites.size() != 1 || root.find('.') != std::string::npos ||
          std::find(macro.parameters.begin(), macro.parameters.end(), root) !=
              macro.parameters.end())
        continue;
      bool constructed = false;
      if (ClosedRootNodes(macro.body, root, sites.front(), &constructed))
        roots.insert(root);
    }
    return roots;
  }
  bool MacroObservesRoot(const std::string &name, const std::string &root,
                         std::set<std::string> *seen) {
    if (!seen->insert(name).second)
      return false;
    const auto &macro = *macros_.at(name);
    std::set<std::string> names, writes;
    std::set<size_t> constructors;
    ReferencedNames(macro.body, &names, &writes, &constructors, {}, false);
    for (const auto &value : macro.defaults)
      ReferencedNames(value, &names);
    if (names.count(root) || writes.count(root) ||
        std::find(macro.parameters.begin(), macro.parameters.end(), root) !=
            macro.parameters.end())
      return true;
    for (const auto &callee : macro_calls_[name])
      if (MacroObservesRoot(callee, root, seen))
        return true;
    return false;
  }
  bool RegionCallsSafe(const Expr &expr, const std::string &root) {
    std::set<std::string> calls, seen;
    Calls(expr, &calls);
    for (const auto &callee : calls)
      if (MacroObservesRoot(callee, root, &seen))
        return false;
    return true;
  }
  bool RegionCallsSafe(const std::vector<Node> &nodes,
                       const std::string &root) {
    for (const auto &node : nodes) {
      if (!RegionCallsSafe(node.expression, root) ||
          (node.predicate && !RegionCallsSafe(*node.predicate, root)) ||
          !RegionCallsSafe(node.body, root) ||
          !RegionCallsSafe(node.otherwise, root))
        return false;
    }
    return true;
  }
  struct ClosedRegion {
    const Node *owner;
    const Node *constructor;
    bool yes;
  };
  static void RegionCandidates(
      const std::vector<Node> &nodes,
      std::map<std::string, std::vector<ClosedRegion>> *candidates) {
    for (const auto &node : nodes) {
      // Only If arms in this lexical frame introduce candidate regions.
      if (node.kind != Node::Kind::If)
        continue;
      for (bool yes : {true, false}) {
        const auto &arm = yes ? node.body : node.otherwise;
        const auto first =
            std::find_if(arm.begin(), arm.end(), [](const Node &n) {
              return n.kind != Node::Kind::Text ||
                     n.text.find_first_not_of(" \t\r\n") != std::string::npos;
            });
        if (first != arm.end() && Constructor(*first) &&
            first->text.find('.') == std::string::npos)
          (*candidates)[first->text].push_back({&node, &*first, yes});
        RegionCandidates(arm, candidates);
      }
    }
  }
  bool ClosedRegionFrame(const std::vector<Node> &nodes,
                         const std::string &root,
                         const std::vector<ClosedRegion> &regions,
                         bool *crossed) {
    for (const auto &node : nodes) {
      if (node.kind == Node::Kind::Macro)
        continue;
      const auto region = [&](bool yes) {
        return std::any_of(regions.begin(), regions.end(), [&](const auto &r) {
          return r.owner == &node && r.yes == yes;
        });
      };
      // Check sibling arms/conditions too, even when textually before the arm.
      if (region(true) || region(false))
        *crossed = true;
      std::set<std::string> reads;
      ReferencedNames(node.expression, &reads);
      if (node.predicate)
        ReferencedNames(*node.predicate, &reads);
      const bool target =
          node.text == root || node.text.rfind(root + ".", 0) == 0;
      if (!ClosedRootExpression(node.expression, root, true) ||
          (node.predicate &&
           !ClosedRootExpression(*node.predicate, root, true)) ||
          reads.count(root) ||
          (*crossed &&
           ((target && (node.kind == Node::Kind::Set ||
                        node.kind == Node::Kind::Capture)) ||
            !RegionCallsSafe(node.expression, root) ||
            (node.predicate && !RegionCallsSafe(*node.predicate, root)))) ||
          LoopBindsRoot(node, root))
        return false;
      switch (node.kind) {
      case Node::Kind::Text:
      case Node::Kind::Output:
      case Node::Kind::Set:
        break;
      case Node::Kind::If:
      case Node::Kind::For:
      case Node::Kind::Capture:
      case Node::Kind::Generation:
        if ((!region(true) &&
             !ClosedRegionFrame(node.body, root, regions, crossed)) ||
            (!region(false) &&
             !ClosedRegionFrame(node.otherwise, root, regions, crossed)))
          return false;
        break;
      default:
        return false;
      }
    }
    return true;
  }
  void DiscoverClosedRegions(const std::vector<Node> &nodes,
                             const std::vector<std::string> &parameters = {}) {
    std::map<std::string, std::vector<ClosedRegion>> candidates;
    RegionCandidates(nodes, &candidates);
    for (const auto &[root, regions] : candidates) {
      if (std::find(parameters.begin(), parameters.end(), root) !=
          parameters.end())
        continue;
      bool valid = true, crossed = false;
      for (const auto &region : regions) {
        bool constructed = false;
        const auto &arm =
            region.yes ? region.owner->body : region.owner->otherwise;
        valid &= ClosedRootNodes(arm, root, region.constructor, &constructed) &&
                 RegionCallsSafe(arm, root);
      }
      if (!valid || !ClosedRegionFrame(nodes, root, regions, &crossed))
        continue;
      for (const auto &region : regions) {
        closed_region_constructors_.insert(region.constructor);
        auto &arms = closed_region_roots_[region.owner];
        (region.yes ? arms.first : arms.second).insert(root);
      }
    }
  }
  void ReferencedNames(const std::vector<Node> &nodes,
                       std::set<std::string> *names,
                       std::set<std::string> *writes,
                       std::set<size_t> *local_namespaces,
                       const std::set<std::string> &excluded = {},
                       bool region_exclusions = true) {
    for (const auto &node : nodes) {
      std::set<std::string> direct;
      ReferencedNames(node.expression, &direct);
      if (node.predicate)
        ReferencedNames(*node.predicate, &direct);
      for (const auto &name : direct)
        if (!excluded.count(name))
          names->insert(name);
      if (node.kind == Node::Kind::Set) {
        const auto dot = node.text.find('.');
        if (dot != std::string::npos) {
          if (!excluded.count(node.text.substr(0, dot))) {
            names->insert(node.text.substr(0, dot));
            writes->insert(node.text.substr(0, dot));
          }
        }
      }
      if (Constructor(node))
        local_namespaces->insert(NamespaceId(node));
      auto yes = excluded, no = excluded;
      if (const auto region = closed_region_roots_.find(&node);
          region_exclusions && region != closed_region_roots_.end()) {
        yes.insert(region->second.first.begin(), region->second.first.end());
        no.insert(region->second.second.begin(), region->second.second.end());
      }
      ReferencedNames(node.body, names, writes, local_namespaces, yes,
                      region_exclusions);
      ReferencedNames(node.otherwise, names, writes, local_namespaces, no,
                      region_exclusions);
    }
  }
  void AnalyzeCaptures(const std::string &name) {
    if (macro_captures_.count(name) || failed_)
      return;
    const auto &macro = *macros_.at(name);
    auto &capture = macro_captures_[name];
    std::set<std::string> names, writes;
    ReferencedNames(macro.body, &names, &writes, &capture.local_namespaces);
    capture.closed_local_roots = ClosedLocalRoots(macro);
    for (const auto &root : capture.closed_local_roots) {
      names.erase(root);
      writes.erase(root);
    }
    for (const auto &value : macro.defaults)
      ReferencedNames(value, &names);
    for (const auto &parameter : macro.parameters)
      names.erase(parameter);
    for (const auto &used : names) {
      if (WorkerIndex(used) != 4)
        capture.workers.insert(used);
      if (module_names_.count(used))
        capture.values.insert(used);
      if (module_bindings_.count(used))
        capture.namespaces.insert(module_bindings_.at(used));
    }
    capture.may_write = !writes.empty();
  }
  void CloseCaptures() {
    // All direct lexical summaries exist before traversing an edge. Monotone
    // union over finite module identities handles cycles without observing a
    // partially discovered signature. Activation-local slots never cross edges.
    bool changed;
    do {
      changed = false;
      for (auto &[name, capture] : macro_captures_) {
        const auto before = capture.values.size() + capture.namespaces.size() +
                            capture.effects.size() + capture.workers.size();
        for (const auto &callee : macro_calls_[name]) {
          const auto &child = macro_captures_.at(callee);
          capture.values.insert(child.values.begin(), child.values.end());
          capture.workers.insert(child.workers.begin(), child.workers.end());
          capture.namespaces.insert(child.namespaces.begin(),
                                    child.namespaces.end());
          capture.effects.insert(child.effects.begin(), child.effects.end());
        }
        // A direct write may use an admitted static alias. Preserve the
        // existing conservative return protocol, including transitively
        // captured slots.
        if (capture.may_write)
          capture.effects.insert(capture.namespaces.begin(),
                                 capture.namespaces.end());
        changed |= before != capture.values.size() + capture.namespaces.size() +
                                 capture.effects.size() +
                                 capture.workers.size();
      }
    } while (changed);
  }
  static State NamespaceSubset(const State &state,
                               const std::set<size_t> &ids) {
    State selected;
    for (const auto id : ids)
      selected.namespaces[id] = state.namespaces.at(id);
    return selected;
  }
  static bool Constructor(const Node &node) {
    return node.kind == Node::Kind::Set &&
           node.expression.kind == Expr::Kind::Call &&
           !node.expression.args.empty() &&
           node.expression.args[0].kind == Expr::Kind::Name &&
           node.expression.args[0].text == "namespace";
  }
  size_t NamespaceId(const Node &node) const {
    return namespace_ids_.at(&node);
  }
  void GatherNamespaces(const std::vector<Node> &nodes) {
    // Namespace values originate only at constructors or direct name aliases.
    // Unite every alias edge, including shadowed names in different frames:
    // this may retain extra fields, but every possible write reaches its
    // constructor's group. Runtime bindings still use the original identities.
    std::map<std::string, std::set<std::string>> fields;
    std::vector<std::pair<std::string, std::string>> aliases;
    const auto gather = [&](const auto &self,
                            const std::vector<Node> &body) -> void {
      for (const auto &node : body) {
        if (Constructor(node)) {
          namespace_ids_.emplace(&node, namespace_nodes_.size());
          namespace_nodes_.push_back(&node);
          auto &target = fields[node.text];
          for (size_t i = 1; i < node.expression.args.size(); ++i)
            if (const auto keyword = KeywordAt(node.expression, i);
                !keyword.empty())
              target.emplace(keyword);
        }
        if (node.kind == Node::Kind::Set) {
          const auto dot = node.text.find('.');
          if (dot != std::string::npos)
            fields[node.text.substr(0, dot)].insert(node.text.substr(dot + 1));
          else if (node.expression.kind == Expr::Kind::Name)
            aliases.emplace_back(node.text, node.expression.text);
        }
        self(self, node.body);
        self(self, node.otherwise);
      }
    };
    gather(gather, nodes);
    bool changed;
    do {
      changed = false;
      for (const auto &[left, right] : aliases) {
        auto &a = fields[left], &b = fields[right];
        const auto before = a.size() + b.size();
        a.insert(b.begin(), b.end());
        b.insert(a.begin(), a.end());
        changed |= before != a.size() + b.size();
      }
    } while (changed);
    // Keep an entry even for fieldless constructors, so every use of an
    // identity has the same ordered layout, including macro ABI transport.
    for (size_t id = 0; id < namespace_nodes_.size(); ++id)
      namespace_fields_[id] = fields[namespace_nodes_[id]->text];
  }
  void Prebind(const std::vector<Node> &nodes, State &state) {
    for (const auto &node : nodes) {
      if (Constructor(node) && !closed_region_constructors_.count(&node)) {
        const auto existing = state.bindings.find(node.text);
        if (existing != state.bindings.end() &&
            existing->second != NamespaceId(node)) {
          Fail(node.offset,
               "conditional namespace rebinding has ambiguous identity");
          continue;
        }
        if (!state.locals.count(node.text))
          state.locals[node.text] = Name(node.text, state, node.offset, false);
        state.bindings[node.text] = NamespaceId(node);
      }
      if (node.kind == Node::Kind::If) {
        Prebind(node.body, state);
        Prebind(node.otherwise, state);
      }
    }
  }
  void ResetLoopNamespaces(const std::vector<Node> &nodes, State &state) {
    for (const auto &node : nodes) {
      if (Constructor(node)) {
        auto &object = state.namespaces.at(NamespaceId(node));
        object.present = Bool(false);
        object.known_present = 0;
        object.may_read_external_fallback = true;
        for (auto &[field, value] : object.fields)
          value = Undefined();
      }
      ResetLoopNamespaces(node.body, state);
      ResetLoopNamespaces(node.otherwise, state);
    }
  }
  // The same finite flatten/merge seam is used by statement and lazy expression
  // branches, and is available for later macro calls that mutate namespaces.
  void NamespaceValues(const State &state, std::vector<std::string> *values,
                       std::vector<std::string> *types) {
    for (const auto &[id, object] : state.namespaces) {
      values->push_back(object.present);
      types->push_back("i1");
      for (const auto &[field, value] : object.fields) {
        values->push_back(Data(value));
        values->push_back(value.kind);
        types->push_back("buffer");
        types->push_back("i64");
      }
    }
  }
  State NamespaceResults(const State &state, std::vector<std::string> *values,
                         std::vector<std::string> *types) {
    State result = state;
    for (auto &[id, object] : result.namespaces) {
      object.present = Fresh();
      object.known_present = -1;
      for (auto &[field, value] : object.fields)
        value = {Fresh(), Fresh(), KnownKind::Unknown, value.tuple_data};
    }
    NamespaceValues(result, values, types);
    return result;
  }
  static std::set<size_t> ChangedNamespaces(const State &incoming,
                                            const State &yes, const State &no) {
    const auto same_value = [](const Value &a, const Value &b) {
      return a.data == b.data && a.kind == b.kind && a.known == b.known &&
             a.tuple_data == b.tuple_data &&
             a.native_integer == b.native_integer &&
             a.native_predicate == b.native_predicate &&
             a.parsed_members == b.parsed_members &&
             a.parsed_count == b.parsed_count &&
             a.native_integer_present == b.native_integer_present;
    };
    const auto same = [&](const State::Namespace &a,
                          const State::Namespace &b) {
      if (a.present != b.present || a.known_present != b.known_present ||
          a.may_read_external_fallback != b.may_read_external_fallback ||
          a.fields.size() != b.fields.size())
        return false;
      for (const auto &[field, value] : a.fields) {
        const auto found = b.fields.find(field);
        if (found == b.fields.end() || !same_value(value, found->second))
          return false;
      }
      return true;
    };
    std::set<size_t> changed;
    // Constructors and macro activation slots have already been allocated.
    // Compare complete descriptors, not inferred value equality: any changed
    // SSA/provenance/presence fact conservatively carries the entire identity.
    for (const auto &[id, object] : incoming.namespaces)
      if (!same(object, yes.namespaces.at(id)) ||
          !same(object, no.namespaces.at(id)))
        changed.insert(id);
    return changed;
  }
  void MergeNamespaces(State &state, State result, const State &yes,
                       const State &no) {
    for (auto &[id, object] : result.namespaces) {
      const auto &a = yes.namespaces.at(id), &b = no.namespaces.at(id);
      object.known_present =
          a.known_present == b.known_present ? a.known_present : -1;
      object.may_read_external_fallback =
          a.may_read_external_fallback || b.may_read_external_fallback;
      for (auto &[field, value] : object.fields) {
        value.known = MergeKind(a.fields.at(field), b.fields.at(field));
        value.tuple_data =
            a.fields.at(field).tuple_data || b.fields.at(field).tuple_data;
      }
      state.namespaces[id] = std::move(object);
    }
  }
  template <typename Yes, typename No>
  void SelectBranches(const std::string &condition, State &state,
                      std::vector<std::string> outputs,
                      const std::vector<std::string> &value_types, Yes yes_fn,
                      No no_fn) {
    State yes = state, no = state;
    std::vector<std::string> a, b;
    const auto yes_body = CaptureBranch([&] { a = yes_fn(yes); });
    const auto no_body = CaptureBranch([&] { b = no_fn(no); });
    const auto changed = ChangedNamespaces(state, yes, no);
    auto types = value_types;
    auto merged =
        NamespaceResults(NamespaceSubset(state, changed), &outputs, &types);
    const auto emit_arm = [&](const std::string &body, const State &branch,
                              std::vector<std::string> values) {
      body_ << body;
      auto arm_types = value_types;
      NamespaceValues(NamespaceSubset(branch, changed), &values, &arm_types);
      Line("scf.yield " + Join(values) + " : " + Join(arm_types));
    };
    Line(Join(outputs) + " = scf.if " + condition + " -> (" + Join(types) +
         ") {");
    ++indent_;
    emit_arm(yes_body, yes, std::move(a));
    --indent_;
    Line("} else {");
    ++indent_;
    emit_arm(no_body, no, std::move(b));
    --indent_;
    Line("}");
    MergeNamespaces(state, std::move(merged), yes, no);
  }
  template <typename Yes, typename No>
  std::string SelectPredicate(const std::string &condition, State &state,
                              Yes yes_fn, No no_fn) {
    const auto result = Fresh();
    SelectBranches(
        condition, state, {result}, {"i1"},
        [&](State &yes) { return std::vector<std::string>{yes_fn(yes)}; },
        [&](State &no) { return std::vector<std::string>{no_fn(no)}; });
    return result;
  }
  template <typename Yes, typename No>
  Value SelectValue(const std::string &condition, State &state, Yes yes_fn,
                    No no_fn) {
    Value result{Fresh(), Fresh()};
    Value a, b;
    SelectBranches(
        condition, state, {result.data, result.kind}, {"buffer", "i64"},
        [&](State &yes) {
          a = yes_fn(yes);
          return std::vector<std::string>{Data(a), a.kind};
        },
        [&](State &no) {
          b = no_fn(no);
          return std::vector<std::string>{Data(b), b.kind};
        });
    result.known = MergeKind(a, b);
    result.tuple_data = a.tuple_data || b.tuple_data;
    return result;
  }
  Value NamespaceField(const std::string &name, const std::string &field,
                       State &state) {
    const auto id = state.bindings.at(name);
    auto &object = state.namespaces.at(id);
    const auto found = object.fields.find(field);
    const auto value =
        found == object.fields.end() ? Undefined() : found->second;
    if (object.known_present == 1)
      return value;
    const auto fallback = state.locals.at(name);
    if (object.known_present == 0)
      return Get(fallback, Literal(field), object.may_read_external_fallback);
    return SelectValue(
        object.present, state, [&](State &) { return value; },
        [&](State &) {
          return Get(fallback, Literal(field),
                     object.may_read_external_fallback);
        });
  }
  Value Name(const std::string &name, State &state, size_t offset,
             bool used = true) {
    if (name == "range") {
      Fail(offset,
           "range values are supported only as immediate loop iterables");
      return Undefined();
    }
    if (name == "loop" && !loops_.empty() && loops_.back().filtered) {
      Fail(offset, "filtered-loop metadata is not supported");
      return Undefined();
    }
    if (macros_.count(name)) {
      Fail(offset, "macro objects cannot escape as values");
      return Undefined();
    }
    if (state.bindings.count(name)) {
      Fail(
          offset,
          "namespace objects support field access and defined tests, not JSON values");
      return Undefined();
    }
    const auto found = state.locals.find(name);
    if (found != state.locals.end()) {
      if (used)
        UseExternal(found->second);
      return found->second;
    }
    if (name == "raise_exception")
      return {Literal(""), I64(8), KnownKind::Callable};
    if (name == "strftime_now") {
      RecordProtected("__loomify_strftime_now");
      const auto capability =
          Get(environment_, Literal("__loomify_strftime_now"));
      const auto present = Compare("eq", capability.kind, I64(2));
      const auto callable = I64(8), absent = I64(7), kind = Fresh();
      Line(kind + " = scf.select " + present + ", " + callable + ", " + absent +
           " : i64");
      return {Data(capability), kind};
    }
    return External(name, used, offset);
  }

  Value Choice(const std::string &condition, const Expr &yes, const Expr &no,
               State &state) {
    return SelectValue(
        condition, state,
        [&](State &branch) { return Expression(yes, branch); },
        [&](State &branch) { return Expression(no, branch); });
  }

  // Truth consumers need only a native predicate. Keep operand-returning
  // and/or in Expression, and merge lazy namespace effects through the same
  // capture/descriptor machinery as value branches.
  std::string Condition(const Expr &expr, State &state) {
    for (const auto &[root, truth] : decision_facts_)
      if (SameExpressionIgnoringLocations(expr, *root))
        return truth;
    if (expr.kind == Expr::Kind::Boolean)
      return Bool(expr.text == "true" || expr.text == "True");
    if (expr.kind == Expr::Kind::Unary && expr.text == "not")
      return Not(Condition(expr.args[0], state));
    if (expr.kind == Expr::Kind::Binary &&
        (expr.text == "and" || expr.text == "or")) {
      const auto left = Condition(expr.args[0], state);
      return SelectPredicate(
          left, state,
          [&](State &branch) {
            return expr.text == "and" ? Condition(expr.args[1], branch)
                                      : Bool(true);
          },
          [&](State &branch) {
            return expr.text == "or" ? Condition(expr.args[1], branch)
                                     : Bool(false);
          });
    }
    if (expr.kind == Expr::Kind::Conditional)
      return SelectPredicate(
          Condition(expr.args[0], state), state,
          [&](State &branch) { return Condition(expr.args[1], branch); },
          [&](State &branch) { return Condition(expr.args[2], branch); });
    return Truth(Expression(expr, state));
  }

  Value Expression(const Expr &expr, State &state) {
    using Kind = Expr::Kind;
    if (failed_)
      return Undefined();
    for (const auto &[root, truth] : decision_facts_)
      if (SameExpressionIgnoringLocations(expr, *root))
        return Boolean(truth);
    switch (expr.kind) {
    case Kind::Name:
      return Name(expr.text, state, expr.offset);
    case Kind::String:
      return String(expr.text);
    case Kind::Integer:
      return IntegerLiteral(expr.text);
    case Kind::Floating:
      return FloatingLiteral(expr.text, expr.offset);
    case Kind::Boolean:
      return Boolean(Bool(expr.text == "true" || expr.text == "True"));
    case Kind::None:
      return {Literal(""), I64(6), KnownKind::None};
    case Kind::Undefined:
      return Undefined();
    case Kind::Unary: {
      if (expr.args[0].kind == Kind::Floating &&
          (expr.text == "+" || expr.text == "-"))
        return FloatingLiteral(expr.text == "-" ? "-" + expr.args[0].text
                                                : expr.args[0].text,
                               expr.args[0].offset);
      if (expr.args[0].kind == Kind::Integer &&
          (expr.text == "+" || expr.text == "-")) {
        const auto &integer = expr.args[0].text;
        return IntegerLiteral(expr.text == "-" && integer != "0" ? "-" + integer
                                                                 : integer);
      }
      if (expr.text == "not")
        return Boolean(Not(Condition(expr.args[0], state)));
      const auto value = Expression(expr.args[0], state);
      if (value.known == KnownKind::Floating && expr.text == "+")
        return value;
      if (value.known == KnownKind::Floating && expr.text == "-") {
        auto result = Pair("jinja.floating_negate", {Data(value), value.kind},
                           {"buffer", "i64"});
        result.known = KnownKind::Floating;
        return result;
      }
      if (expr.text == "+")
        return Integer(ToInteger(value));
      if (expr.text == "-") {
        const auto scalar = ToInteger(value), zero = I64(0), negated = Fresh();
        Require(Compare("ne", scalar, I64(std::numeric_limits<int64_t>::min())),
                Literal("template integer negation exceeds signed range"));
        Line(negated + " = scalar.subi " + zero + ", " + scalar + " : i64");
        return Integer(negated);
      }
      break;
    }
    case Kind::Binary: {
      const auto left = Expression(expr.args[0], state);
      if (expr.text == "and" || expr.text == "or") {
        const auto truth = Truth(left);
        return SelectValue(
            truth, state,
            [&](State &branch) {
              return expr.text == "and" ? Expression(expr.args[1], branch)
                                        : left;
            },
            [&](State &branch) {
              return expr.text == "or" ? Expression(expr.args[1], branch)
                                       : left;
            });
      }
      const auto right = Expression(expr.args[1], state);
      if (expr.text == "+") {
        if (left.tuple_data || right.tuple_data) {
          Fail(expr.offset,
               "tuple-derived addition is outside the supported list domain");
          return Undefined();
        }
        if ((left.known == KnownKind::Integer ||
             !left.native_integer.empty()) &&
            (right.known == KnownKind::Integer ||
             !right.native_integer.empty()))
          return Integer(Call("jinja.add_integer",
                              {ToInteger(left), ToInteger(right)},
                              {"i64", "i64"}, "i64"));
        if (left.known == KnownKind::String && right.known == KnownKind::String)
          return {Concat(Data(left), Data(right)), I64(0), KnownKind::String};
        auto result =
            Pair("jinja.add", {Data(left), left.kind, Data(right), right.kind},
                 {"buffer", "i64", "buffer", "i64"});
        const auto integral = [](KnownKind kind) {
          return kind == KnownKind::Integer || kind == KnownKind::Boolean;
        };
        if (integral(left.known) && integral(right.known))
          SetKnownResultKind(result, KnownKind::Integer);
        // The checked generic operation can succeed with a list operand only
        // as list+list. Keep its validation, but publish that successful result
        // tag directly rather than rediscover it across helper/namespace phis.
        if (left.known == KnownKind::List || right.known == KnownKind::List) {
          SetKnownResultKind(result, KnownKind::List);
        }
        return result;
      }
      if (expr.text == "~")
        return {Concat(ToString(left), ToString(right)), I64(0),
                KnownKind::String};
      if (expr.text == "%")
        return Integer(Call("jinja.remainder",
                            {ToInteger(left), ToInteger(right)}, {"i64", "i64"},
                            "i64"));
      if (expr.text == "==" || expr.text == "!=") {
        // Direct ordinals retain native integers, including an explicit
        // Undefined presence bit for an absent current call. No text is needed
        // to compare two proven signed integers (or two absent values).
        if (!left.native_integer.empty() && !right.native_integer.empty()) {
          auto equal = Compare("eq", left.native_integer, right.native_integer);
          if (!left.native_integer_present.empty() ||
              !right.native_integer_present.empty()) {
            const auto a = left.native_integer_present.empty()
                               ? Bool(true)
                               : left.native_integer_present;
            const auto b = right.native_integer_present.empty()
                               ? Bool(true)
                               : right.native_integer_present;
            const auto both = Fresh(), numeric = Fresh(), absent = Fresh(),
                       result = Fresh();
            Line(both + " = scalar.andi " + a + ", " + b + " : i1");
            Line(numeric + " = scalar.andi " + both + ", " + equal + " : i1");
            const auto na = Not(a), nb = Not(b);
            Line(absent + " = scalar.andi " + na + ", " + nb + " : i1");
            Line(result + " = scalar.ori " + numeric + ", " + absent + " : i1");
            equal = result;
          }
          return Boolean(expr.text == "!=" ? Not(equal) : equal);
        }
        auto equal = Call("jinja.equal",
                          {Data(left), left.kind, Data(right), right.kind},
                          {"buffer", "i64", "buffer", "i64"}, "i1");
        return Boolean(expr.text == "!=" ? Not(equal) : equal);
      }
      if (expr.text == "in" || expr.text == "not in") {
        auto contains = Call("jinja.contains",
                             {Data(right), right.kind, Data(left), left.kind},
                             {"buffer", "i64", "buffer", "i64"}, "i1");
        return Boolean(expr.text == "not in" ? Not(contains) : contains);
      }
      const std::map<std::string, std::string> predicates = {
          {"<", "slt"}, {"<=", "sle"}, {">", "sgt"}, {">=", "sge"}};
      const auto predicate = predicates.find(expr.text);
      if (predicate != predicates.end() &&
          (left.known == KnownKind::Floating ||
           right.known == KnownKind::Floating)) {
        const std::map<std::string, int64_t> modes{
            {"<", 0}, {"<=", 1}, {">", 2}, {">=", 3}};
        return Boolean(Call("jinja.floating_order",
                            {Data(left), left.kind, Data(right), right.kind,
                             I64(modes.at(expr.text))},
                            {"buffer", "i64", "buffer", "i64", "i64"}, "i1"));
      }
      if (predicate != predicates.end())
        return Boolean(
            Compare(predicate->second, ToInteger(left), ToInteger(right)));
      if (expr.text == "-") {
        const auto a = ToInteger(left), b = ToInteger(right), result = Fresh();
        Line(result + " = scalar.subi " + a + ", " + b + " : i64");
        const auto a_negative = Compare("slt", a, I64(0));
        const auto b_negative = Compare("slt", b, I64(0));
        const auto r_negative = Compare("slt", result, I64(0));
        const auto different = Fresh(), changed = Fresh(), overflow = Fresh();
        Line(different + " = scalar.cmpi ne, " + a_negative + ", " +
             b_negative + " : i1");
        Line(changed + " = scalar.cmpi ne, " + a_negative + ", " + r_negative +
             " : i1");
        Line(overflow + " = scalar.andi " + different + ", " + changed +
             " : i1");
        Require(Not(overflow),
                Literal("template integer subtraction exceeds signed range"));
        return Integer(result);
      }
      break;
    }
    case Kind::Conditional:
      return Choice(Condition(expr.args[0], state), expr.args[1], expr.args[2],
                    state);
    case Kind::GetAttr:
      if (CompletionRoot(expr.args[0]))
        return CompletionField(expr.text);
      if (expr.args[0].kind == Kind::Name &&
          state.bindings.count(expr.args[0].text))
        return NamespaceField(expr.args[0].text, expr.text, state);
      if (expr.args[0].kind == Kind::Name && expr.args[0].text == "loop" &&
          !loops_.empty())
        return LoopAttribute(expr, state);
      return Get(Expression(expr.args[0], state), Literal(expr.text));
    case Kind::GetItem: {
      if (CompletionRoot(expr.args[0]) && expr.args[1].kind == Kind::String)
        return CompletionField(expr.args[1].text);
      const auto value = Expression(expr.args[0], state);
      const auto key = Expression(expr.args[1], state);
      if (key.known == KnownKind::String)
        return Get(value, Data(key));
      if (key.known == KnownKind::Integer)
        return TupleResult(Pair("jinja.index",
                                {Data(value), value.kind, ToInteger(key)},
                                {"buffer", "i64", "i64"}),
                           value);
      if (key.known == KnownKind::Boolean) {
        const auto yes = I64(1), no = I64(0), ordinal = Fresh();
        Line(ordinal + " = scf.select " + Compare("eq", key.kind, I64(4)) +
             ", " + yes + ", " + no + " : i64");
        return TupleResult(Pair("jinja.index",
                                {Data(value), value.kind, ordinal},
                                {"buffer", "i64", "i64"}),
                           value);
      }
      if (key.known == KnownKind::None || key.known == KnownKind::Undefined ||
          key.known == KnownKind::List || key.known == KnownKind::Tuple ||
          key.known == KnownKind::Mapping) {
        // JSON objects have string keys, and sequences have integral indices.
        // A bad key is missing, but a missing subject must still raise.
        Require(Compare("ne", value.kind, I64(7)),
                Literal("cannot access a member of Undefined"));
        return Undefined();
      }
      // Unknown keys retain checked generic item semantics. In particular an
      // invalid ordinary key produces Undefined, rather than eagerly parsing
      // every nonstring key as an integer or assuming a branch's impossible
      // tag.
      return TupleResult(Pair("jinja.item",
                              {Data(value), value.kind, Data(key), key.kind},
                              {"buffer", "i64", "buffer", "i64"}),
                         value);
    }
    case Kind::Slice: {
      const auto value = Expression(expr.args[0], state);
      const bool omitted_begin = expr.args[1].kind == Kind::None;
      const bool omitted_end = expr.args[2].kind == Kind::None;
      const auto begin = expr.args[1].kind == Kind::None
                             ? I64(0)
                             : ToInteger(Expression(expr.args[1], state));
      const auto end = expr.args[2].kind == Kind::None
                           ? I64(std::numeric_limits<int64_t>::max())
                           : ToInteger(Expression(expr.args[2], state));
      const bool reverse = expr.args[3].kind == Kind::Unary &&
                           expr.args[3].text == "-" &&
                           expr.args[3].args[0].kind == Kind::Integer &&
                           expr.args[3].args[0].text == "1";
      const bool forward = expr.args[3].kind == Kind::Unary &&
                           expr.args[3].text == "+" &&
                           expr.args[3].args[0].kind == Kind::Integer &&
                           expr.args[3].args[0].text == "1";
      if (expr.args[3].kind != Kind::None && !reverse && !forward &&
          !(expr.args[3].kind == Kind::Integer && expr.args[3].text == "1")) {
        Fail(
            expr.offset,
            "slice steps other than 1 or -1 are not supported by this compiler checkpoint");
        return Undefined();
      }
      auto result =
          reverse ? Pair("jinja.reverse_slice",
                         {Data(value), value.kind, begin, end, I64(-1),
                          Bool(omitted_begin), Bool(omitted_end)},
                         {"buffer", "i64", "i64", "i64", "i64", "i1", "i1"})
                  : Pair("jinja.slice", {Data(value), value.kind, begin, end},
                         {"buffer", "i64", "i64", "i64"});
      // A slice can only return the same supported sequence family or error.
      if (value.known == KnownKind::String || value.known == KnownKind::List ||
          value.known == KnownKind::Tuple)
        SetKnownResultKind(result, value.known);
      result.tuple_data = value.tuple_data;
      return result;
    }
    case Kind::Test:
      return Test(expr, state);
    case Kind::Filter:
      return Filter(expr, state);
    case Kind::Call:
      return Function(expr, state);
    case Kind::List:
    case Kind::Tuple:
    case Kind::Dict:
      return Collection(expr, state);
    }
    Fail(expr.offset, "unsupported expression operation: " + expr.text);
    return Undefined();
  }

  Value LoopRow(const Loop &loop, const std::string &ordinal) {
    if (!loop.range_start.empty())
      return Integer(Call("jinja.range_at",
                          {loop.range_start, loop.range_step, ordinal},
                          {"i64", "i64", "i64"}, "i64"));
    if (!loop.members.empty())
      return TupleResult(
          Pair("jinja.member",
               {loop.sequence.data, loop.members, loop.count, ordinal},
               {"buffer", "buffer", "i64", "i64"}),
          loop.sequence);
    return TupleResult(Pair("jinja.index",
                            {Data(loop.sequence), loop.sequence.kind, ordinal},
                            {"buffer", "i64", "i64"}),
                       loop.sequence);
  }

  Value LoopAttribute(const Expr &expr, State &) {
    const auto &loop = loops_.back();
    if (loop.filtered) {
      Fail(expr.offset, "filtered-loop metadata is not supported");
      return Undefined();
    }
    if (expr.text == "index0")
      return Integer(loop.position);
    if (expr.text == "index") {
      const auto one = I64(1), next = Fresh();
      Line(next + " = scalar.addi " + loop.position + ", " + one + " : i64");
      return Integer(next);
    }
    if (expr.text == "first")
      return Boolean(Compare("eq", loop.position, I64(0)));
    if (expr.text == "length")
      return Integer(loop.count);
    if (expr.text == "revindex" || expr.text == "revindex0") {
      const auto reverse = Fresh();
      Line(reverse + " = scalar.subi " + loop.count + ", " + loop.position +
           " : i64");
      if (expr.text == "revindex")
        return Integer(reverse);
      const auto previous = Fresh(), one = I64(1);
      Line(previous + " = scalar.subi " + reverse + ", " + one + " : i64");
      return Integer(previous);
    }
    const auto one = I64(1), next = Fresh();
    Line(next + " = scalar.addi " + loop.position + ", " + one + " : i64");
    if (expr.text == "last")
      return Boolean(Compare("eq", next, loop.count));
    if (expr.text == "previtem" || expr.text == "nextitem") {
      const auto position = Fresh();
      Line(position + " = scalar." +
           (expr.text == "previtem" ? "subi " : "addi ") + loop.position +
           ", " + one + " : i64");
      const auto exists = expr.text == "previtem"
                              ? Compare("sgt", loop.position, I64(0))
                              : Compare("slt", position, loop.count);
      Value result{Fresh(), Fresh()};
      Line(result.data + ", " + result.kind + " = scf.if " + exists +
           " -> (buffer, i64) {");
      ++indent_;
      const auto value = LoopRow(loop, position);
      Line("scf.yield " + Data(value) + ", " + value.kind + " : buffer, i64");
      --indent_;
      Line("} else {");
      ++indent_;
      const auto absent = Undefined();
      Line("scf.yield " + Data(absent) + ", " + absent.kind + " : buffer, i64");
      --indent_;
      Line("}");
      result.tuple_data = loop.sequence.tuple_data;
      return result;
    }
    Fail(expr.offset, "unsupported loop attribute: " + expr.text);
    return Undefined();
  }

  Value Test(const Expr &expr, State &state) {
    if (expr.args.size() != 1) {
      Fail(expr.offset, "this test does not accept arguments: " + expr.text);
      return Undefined();
    }
    if (expr.args[0].kind == Expr::Kind::Name &&
        state.bindings.count(expr.args[0].text) &&
        (expr.text == "defined" || expr.text == "undefined")) {
      const auto &name = expr.args[0].text;
      const auto &object = state.namespaces.at(state.bindings.at(name));
      const auto fallback = Compare("ne", state.locals.at(name).kind, I64(7)),
                 defined = Fresh();
      Line(defined + " = scalar.ori " + object.present + ", " + fallback +
           " : i1");
      return Boolean(expr.text == "defined" ? defined : Not(defined));
    }
    const auto value = Expression(expr.args[0], state);
    std::vector<int64_t> kinds;
    if (expr.text == "defined")
      return Boolean(Compare("ne", value.kind, I64(7)));
    if (expr.text == "undefined")
      kinds = {7};
    else if (expr.text == "none")
      kinds = {6};
    else if (expr.text == "string")
      kinds = {0};
    else if (expr.text == "mapping")
      kinds = {2};
    // Default Jinja Undefined supplies an empty iterator. The original Llama
    // tool-content branch consequently reaches tojson, which rejects Undefined.
    else if (expr.text == "iterable" || expr.text == "sequence")
      kinds = {0, 2, 3, 7};
    else if (expr.text == "number")
      kinds = {1, 4, 5};
    else if (expr.text == "boolean")
      kinds = {4, 5};
    else if (expr.text == "true")
      kinds = {4};
    else if (expr.text == "false")
      kinds = {5};
    else {
      Fail(expr.offset, "unsupported value test: " + expr.text);
      return Undefined();
    }
    auto condition = Bool(false);
    for (int64_t kind : kinds) {
      const auto matches = Compare("eq", value.kind, I64(kind)), next = Fresh();
      Line(next + " = scalar.ori " + condition + ", " + matches + " : i1");
      condition = next;
    }
    return Boolean(condition);
  }

  Value Filter(const Expr &expr, State &state) {
    if (expr.args.empty()) {
      Fail(expr.offset, "filter needs a subject");
      return Undefined();
    }
    // reject is a source iterator, not an ordinary list-valued expression.
    // Fuse only its immediate consumers and defer consumption until after
    // join's delimiter expression and conversion, as Jinja's lazy iterator
    // requires.
    const auto &subject = expr.args[0];
    if (expr.text == "list" && subject.kind == Expr::Kind::Filter &&
        subject.text == "map") {
      if (expr.args.size() != 1 || subject.args.size() != 2 ||
          subject.args[1].kind != Expr::Kind::String ||
          subject.args[1].text != "upper" ||
          std::any_of(subject.keywords.begin(), subject.keywords.end(),
                      [](const auto &keyword) { return !keyword.empty(); })) {
        Fail(
            expr.offset,
            "map supports literal positional 'upper' with an immediate explicit list consumer");
        return Undefined();
      }
      const auto input = Expression(subject.args[0], state);
      uses_collections_ = true;
      auto result = Pair("jinja.map_upper_list", {Data(input), input.kind},
                         {"buffer", "i64"});
      SetKnownResultKind(result, KnownKind::List);
      return result;
    }
    if (expr.text == "map") {
      Fail(expr.offset,
           "map iterator requires an immediate explicit list consumer");
      return Undefined();
    }
    if ((expr.text == "list" || expr.text == "join") &&
        subject.kind == Expr::Kind::Filter && subject.text == "reject") {
      if (subject.args.size() != 3 ||
          subject.args[1].kind != Expr::Kind::String ||
          subject.args[1].text != "equalto" ||
          std::any_of(subject.keywords.begin(), subject.keywords.end(),
                      [](const auto &keyword) { return !keyword.empty(); }) ||
          (expr.text == "list" && expr.args.size() != 1) ||
          (expr.text == "join" &&
           (expr.args.size() > 2 ||
            (expr.keywords.size() > 1 && !KeywordAt(expr, 1).empty() &&
             KeywordAt(expr, 1) != "d")))) {
        Fail(expr.offset,
             "reject supports positional equalto with immediate join or list");
        return Undefined();
      }
      const auto input = Expression(subject.args[0], state);
      const auto rejected = Expression(subject.args[2], state);
      std::string delimiter;
      if (expr.text == "join")
        delimiter =
            ToString(expr.args.size() == 2 ? Expression(expr.args[1], state)
                                           : String(""));
      auto result = Pair("jinja.reject_equalto",
                         {Data(input), input.kind, Data(rejected),
                          rejected.kind, Bool(expr.text == "join"),
                          expr.text == "join" ? delimiter : Literal("")},
                         {"buffer", "i64", "buffer", "i64", "i1", "buffer"});
      SetKnownResultKind(result, expr.text == "join" ? KnownKind::String
                                                     : KnownKind::List);
      return result;
    }
    if (expr.text == "reject") {
      Fail(
          expr.offset,
          "reject iterator requires an immediate join or explicit list consumer");
      return Undefined();
    }
    const auto value = Expression(expr.args[0], state);
    if (expr.text == "float") {
      if (expr.args.size() != 1) {
        Fail(expr.offset,
             "float supports no arguments and finite numeric/boolean inputs");
        return Undefined();
      }
      auto result = Pair("jinja.floating_value", {Data(value), value.kind},
                         {"buffer", "i64"});
      result.known = KnownKind::Floating;
      return result;
    }
    if (expr.text == "lower" || expr.text == "upper") {
      if (expr.args.size() != 1 ||
          std::any_of(expr.keywords.begin(), expr.keywords.end(),
                      [](const auto &keyword) { return !keyword.empty(); })) {
        Fail(expr.offset, expr.text + " supports no filter arguments");
        return Undefined();
      }
      uses_casing_ = true;
      return {Call("jinja." + expr.text, {Data(value), value.kind},
                   {"buffer", "i64"}, "buffer"),
              I64(0), KnownKind::String};
    }
    if (expr.text == "sort") {
      if (expr.args.size() != 2 || expr.keywords.size() != 2 ||
          KeywordAt(expr, 1) != "attribute" ||
          expr.args[1].kind != Expr::Kind::String ||
          expr.args[1].text != "type") {
        Fail(
            expr.offset,
            "sort supports only literal attribute='type' with default ordering");
        return Undefined();
      }
      uses_collections_ = true;
      auto result = TupleResult(
          Pair("jinja.sort_type", {Data(value), value.kind}, {"buffer", "i64"}),
          value);
      SetKnownResultKind(result, KnownKind::List);
      return result;
    }
    if (expr.text == "dictsort") {
      bool sensitive = false;
      if (!internal::DictSortCase(expr, &sensitive) ||
          items_expression_ != &expr) {
        Fail(
            expr.offset,
            "dictsort supports literal case_sensitive and immediate loop consumption only");
        return Undefined();
      }
      uses_collections_ = true;
      return TupleResult(
          Pair(sensitive ? "jinja.dictsort_sensitive" : "jinja.dictsort",
               {Data(value), value.kind}, {"buffer", "i64"}),
          value);
    }
    if (expr.text == "min") {
      if (expr.args.size() != 1 ||
          std::any_of(expr.keywords.begin(), expr.keywords.end(),
                      [](const auto &keyword) { return !keyword.empty(); })) {
        Fail(
            expr.offset,
            "min supports only a no-argument signed64 integer/boolean array reduction");
        return Undefined();
      }
      // Tuple-backed sequences use the same array storage. Only a validated
      // scalar winner escapes, with its original numeric/boolean/Undefined tag.
      return Pair("jinja.min", {Data(value), value.kind}, {"buffer", "i64"});
    }
    if (expr.text == "replace") {
      std::vector<Value> arguments(3);
      bool supplied[3] = {};
      size_t positional = 0;
      const std::vector<std::string> names{"old", "new", "count"};
      for (size_t i = 1; i < expr.args.size(); ++i) {
        const auto keyword = KeywordAt(expr, i);
        const size_t slot =
            keyword.empty() ? positional++
                            : std::find(names.begin(), names.end(), keyword) -
                                  names.begin();
        if (slot >= 3 || supplied[slot]) {
          Fail(expr.offset, "invalid or duplicate replace argument");
          return Undefined();
        }
        arguments[slot] = Expression(expr.args[i], state);
        supplied[slot] = true;
      }
      if (!supplied[0] || !supplied[1]) {
        Fail(expr.offset, "replace requires old and new arguments");
        return Undefined();
      }
      if (!supplied[2])
        arguments[2] = {Literal("-1"), I64(1), KnownKind::Integer};
      return Replace(value, arguments, false);
    }
    if (expr.text == "list" && expr.args.size() == 1) {
      auto result = TupleResult(
          Pair("jinja.list", {Data(value), value.kind}, {"buffer", "i64"}),
          value);
      SetKnownResultKind(result, KnownKind::List);
      return result;
    }
    if (expr.text == "join" && expr.args.size() <= 2) {
      if (expr.keywords.size() > 1 && !KeywordAt(expr, 1).empty() &&
          KeywordAt(expr, 1) != "d") {
        Fail(expr.offset, "join supports only the delimiter argument");
        return Undefined();
      }
      const auto separator =
          expr.args.size() == 2 ? Expression(expr.args[1], state) : String("");
      auto result =
          Pair("jinja.join_values",
               {Data(value), value.kind, Data(separator), separator.kind},
               {"buffer", "i64", "buffer", "i64"});
      SetKnownResultKind(result, KnownKind::String);
      return result;
    }
    if (expr.text == "items" && expr.args.size() == 1) {
      if (items_expression_ != &expr) {
        Fail(expr.offset,
             "items views are supported only as immediate loop iterables");
        return Undefined();
      }
      return TupleResult(Pair("jinja.items",
                              {Data(value), value.kind, Bool(true)},
                              {"buffer", "i64", "i1"}),
                         value);
    }
    if (expr.text == "default" || expr.text == "d") {
      internal::DefaultFilterArguments arguments;
      Diagnostic diagnostic;
      if (!internal::BindDefaultFilter(expr, &arguments, &diagnostic)) {
        Fail(diagnostic.offset, diagnostic.message);
        return Undefined();
      }
      Value fallback, boolean;
      for (size_t i = 1; i < expr.args.size(); ++i) {
        auto argument = Expression(expr.args[i], state);
        if (&expr.args[i] == arguments.fallback)
          fallback = std::move(argument);
        else
          boolean = std::move(argument);
      }
      if (!arguments.fallback)
        fallback = String("");
      if (!arguments.boolean)
        boolean = Boolean(Bool(false));
      auto result = Pair("jinja.default",
                         {Data(value), value.kind, Data(fallback),
                          fallback.kind, Data(boolean), boolean.kind},
                         {"buffer", "i64", "buffer", "i64", "buffer", "i64"});
      result.tuple_data = value.tuple_data || fallback.tuple_data;
      return result;
    }
    if ((expr.text == "first" || expr.text == "last") && expr.args.size() == 1)
      return TupleResult(Pair("jinja." + expr.text, {Data(value), value.kind},
                              {"buffer", "i64"}),
                         value);
    if (expr.text == "trim" && expr.args.size() == 1) {
      auto result =
          Pair("jinja.trim", {Data(value), value.kind}, {"buffer", "i64"});
      SetKnownResultKind(result, KnownKind::String);
      return result;
    }
    if ((expr.text == "length" || expr.text == "count") &&
        expr.args.size() == 1) {
      const auto length = Call("jinja.length", {Data(value), value.kind},
                               {"buffer", "i64"}, "i64");
      return Integer(length);
    }
    if (expr.text == "safe" && expr.args.size() == 1)
      return {ToString(value), I64(0), KnownKind::String};
    if (expr.text == "string" && expr.args.size() == 1)
      return {ToString(value), I64(0), KnownKind::String};
    if (expr.text == "tojson") {
      int64_t indent = -1;
      bool sort_keys = false;
      if (!internal::ToJsonIndent(expr, &indent, &sort_keys)) {
        Fail(expr.offset,
             "tojson supports literal indent=2/4 or supported separators, "
             "optionally with ensure_ascii=False");
        return Undefined();
      }
      return {Call(sort_keys ? "jinja.tojson_sorted" : "jinja.tojson",
                   {Data(value), value.kind, I64(indent)},
                   {"buffer", "i64", "i64"}, "buffer"),
              I64(0), KnownKind::String};
    }
    Fail(expr.offset, "unsupported filter or arguments: " + expr.text);
    return Undefined();
  }

  Value Replace(const Value &subject, const std::vector<Value> &arguments,
                bool method) {
    auto result =
        Pair("jinja.replace",
             {Data(subject), subject.kind, Data(arguments[0]),
              arguments[0].kind, Data(arguments[1]), arguments[1].kind,
              Data(arguments[2]), arguments[2].kind, Bool(method)},
             {"buffer", "i64", "buffer", "i64", "buffer", "i64", "buffer",
              "i64", "i1"});
    SetKnownResultKind(result, KnownKind::String);
    return result;
  }

  std::string MacroIdentity() const {
    std::ostringstream identity;
    identity << source_.size() << ':' << source_;
    const auto names = [&](const char *label, const auto &values) {
      identity << '\n' << label << ':';
      for (const auto &value : values)
        identity << value << ',';
    };
    for (const auto &[name, node] : macros_) {
      identity << "\nmacro:" << name;
      const auto &capture = macro_captures_.at(name);
      names("values", capture.values);
      names("workers", capture.workers);
      names("closed", capture.closed_local_roots);
      names("calls", macro_calls_.at(name));
      auto ids = capture.namespaces;
      ids.insert(capture.local_namespaces.begin(),
                 capture.local_namespaces.end());
      // Another product may retain the same macro and omit an unrelated
      // earlier constructor. Describe only this macro's ordered slots.
      for (const auto id : ids) {
        const auto &node = *namespace_nodes_[id];
        identity << "\nslot:" << node.offset << ':' << node.end << ':'
                 << node.text << ':' << capture.namespaces.count(id) << ':'
                 << capture.effects.count(id) << ':'
                 << capture.local_namespaces.count(id);
        names("fields", namespace_fields_.at(id));
      }
    }
    return identity.str();
  }

  std::string MacroSymbol(const std::string &name) {
    return std::string(SymbolPrefix()) + "macro." + name;
  }
  bool InlineEffectfulMacro(const std::string &name) const {
    if (macro_captures_.at(name).effects.empty())
      return false;
    // Keep mutation-state facts in an acyclic caller instead of propagating
    // wide worker returns. Recursive workers must retain their call boundary.
    std::set<std::string> pending = macro_calls_.at(name), seen;
    while (!pending.empty()) {
      const auto current = *pending.begin();
      pending.erase(pending.begin());
      if (current == name)
        return false;
      if (!seen.insert(current).second)
        continue;
      const auto &calls = macro_calls_.at(current);
      pending.insert(calls.begin(), calls.end());
    }
    return true;
  }
  Value MacroCall(const Expr &expr, State &state) {
    const auto &name = expr.args[0].text;
    if (!in_macro_)
      called_macros_.insert(name);
    const auto &macro = *macros_.at(name);
    const auto &captures = macro_captures_.at(name);
    if (!in_macro_ && !state.defined_macros.count(name)) {
      Fail(expr.offset, "macro call precedes its declaration: " + name);
      return Undefined();
    }
    if (!in_macro_) {
      std::set<std::string> pending{name}, seen;
      while (!pending.empty()) {
        const auto current = *pending.begin();
        pending.erase(pending.begin());
        if (!seen.insert(current).second)
          continue;
        if (!state.defined_macros.count(current)) {
          Fail(expr.offset,
               "macro dependency is not declared at this call: " + current);
          return Undefined();
        }
        pending.insert(macro_calls_[current].begin(),
                       macro_calls_[current].end());
      }
    }
    std::vector<Value> parameters(macro.parameters.size());
    std::vector<bool> supplied(parameters.size(), false);
    size_t positional = 0;
    for (size_t i = 1; i < expr.args.size(); ++i) {
      size_t parameter = positional++;
      if (const auto keyword = KeywordAt(expr, i); !keyword.empty()) {
        const auto found = std::find(macro.parameters.begin(),
                                     macro.parameters.end(), keyword);
        parameter = found - macro.parameters.begin();
      }
      if (parameter >= parameters.size() || supplied[parameter]) {
        Fail(expr.offset, "invalid or duplicate macro argument: " + name);
        return Undefined();
      }
      parameters[parameter] = Expression(expr.args[i], state);
      if (parameters[parameter].tuple_data) {
        Fail(
            expr.offset,
            "tuple-derived macro arguments are outside the supported list domain");
        return Undefined();
      }
      supplied[parameter] = true;
    }
    std::vector<std::string> arguments{Data(environment_)}, types{"buffer"};
    for (size_t i = 0; i < parameters.size(); ++i) {
      if (!supplied[i])
        parameters[i] = Undefined();
      arguments.insert(
          arguments.end(),
          {Data(parameters[i]), parameters[i].kind, Bool(supplied[i])});
      types.insert(types.end(), {"buffer", "i64", "i1"});
    }
    for (const auto &capture : captures.values) {
      const auto found = state.module_locals.find(capture);
      const auto value = found == state.module_locals.end()
                             ? External(capture, false, expr.offset)
                             : found->second;
      const auto namespace_binding = state.bindings.find(capture);
      if (namespace_binding == state.bindings.end() ||
          state.namespaces.at(namespace_binding->second)
              .may_read_external_fallback)
        UseExternal(value);
      if (value.tuple_data) {
        Fail(
            expr.offset,
            "tuple-derived macro captures are outside the supported list domain");
        return Undefined();
      }
      arguments.insert(arguments.end(), {Data(value), value.kind});
      types.insert(types.end(), {"buffer", "i64"});
    }
    for (const auto &name : captures.workers) {
      const auto role = WorkerIndex(name);
      const auto &worker = worker_values_.at(name);
      arguments.push_back(role % 2 == 0 ? worker.data : worker.native_integer);
      types.push_back(role % 2 == 0 ? "buffer" : "i64");
      if (role >= 2) {
        arguments.push_back(role == 2 ? Compare("ne", worker.kind, I64(7))
                                      : worker.native_integer_present);
        types.push_back("i1");
      }
    }
    NamespaceValues(NamespaceSubset(state, captures.namespaces), &arguments,
                    &types);
    const auto output = Fresh();
    std::vector<std::string> results{output}, result_types{"buffer"};
    auto updated = NamespaceResults(NamespaceSubset(state, captures.effects),
                                    &results, &result_types);
    Line(Join(results) + " = func.call @" + MacroSymbol(name) + "(" +
         Join(arguments) + ") : (" + Join(types) + ") -> (" +
         Join(result_types) + ")");
    for (auto &[id, object] : updated.namespaces) {
      // A macro can mutate captured fields, but cannot construct or delete the
      // caller's namespace identity. Its own constructors use distinct slots.
      object.present = state.namespaces.at(id).present;
      object.known_present = state.namespaces.at(id).known_present;
      state.namespaces[id] = std::move(object);
    }
    return {output, I64(0), KnownKind::String};
  }
  void EmitMacro(const Node &macro) {
    const auto &captures = macro_captures_.at(macro.text);
    State state;
    state.module_frame = false;
    state.bindings = module_bindings_;
    auto saved_environment = environment_;
    auto saved_workers = worker_values_;
    worker_values_.clear();
    auto saved_loops = std::move(loops_);
    loops_.clear();
    in_macro_ = true;
    current_macro_ = macro.text;
    std::vector<std::string> arguments{"%environment: buffer"};
    std::vector<std::string> provided;
    for (const auto &parameter : macro.parameters) {
      Value value{Fresh(), Fresh()};
      const auto present = Fresh();
      arguments.insert(
          arguments.end(),
          {value.data + ": buffer", value.kind + ": i64", present + ": i1"});
      state.locals[parameter] = value;
      provided.push_back(present);
      state.bindings.erase(parameter);
    }
    for (const auto &capture : captures.values) {
      const Value value{Fresh(), Fresh()};
      arguments.insert(arguments.end(),
                       {value.data + ": buffer", value.kind + ": i64"});
      state.module_locals[capture] = value;
      if (!state.locals.count(capture))
        state.locals[capture] = value;
    }
    std::vector<std::tuple<size_t, std::string, std::string>> worker_parameters;
    for (const auto &name : captures.workers) {
      const auto role = WorkerIndex(name);
      const auto value = Fresh(), present = role >= 2 ? Fresh() : std::string{};
      arguments.push_back(value + (role % 2 == 0 ? ": buffer" : ": i64"));
      if (role >= 2)
        arguments.push_back(present + ": i1");
      worker_parameters.emplace_back(role, value, present);
    }
    std::vector<std::string> result_types{"buffer"};
    for (const auto id : captures.namespaces) {
      auto &object = state.namespaces[id];
      object.present = Fresh();
      object.known_present = -1;
      arguments.push_back(object.present + ": i1");
      if (captures.effects.count(id))
        result_types.push_back("i1");
      for (const auto &field : namespace_fields_.at(id)) {
        const Value value{Fresh(), Fresh()};
        object.fields[field] = value;
        arguments.insert(arguments.end(),
                         {value.data + ": buffer", value.kind + ": i64"});
        if (captures.effects.count(id))
          result_types.insert(result_types.end(), {"buffer", "i64"});
      }
    }
    Line(std::string(InlineEffectfulMacro(macro.text) ? "func.def inline @"
                                                      : "func.def @") +
         MacroSymbol(macro.text) + "(" + Join(arguments) + ") -> (" +
         Join(result_types) + ") {");
    ++indent_;
    BeginFunctionOperands();
    environment_ = {"%environment", I64(2), KnownKind::Mapping};
    for (const auto &[role, value, present] : worker_parameters)
      BindWorker(role, value, present);
    StartOutput(state);
    for (const auto id : captures.local_namespaces)
      if (!state.namespaces.count(id)) {
        auto &object = state.namespaces[id];
        object.present = Bool(false);
        for (const auto &field : namespace_fields_.at(id))
          object.fields[field] = Undefined();
      }
    ResetLoopNamespaces(macro.body, state);
    const size_t first_default =
        macro.parameters.size() - macro.defaults.size();
    for (size_t i = first_default; i < macro.parameters.size(); ++i) {
      const auto original = state.locals.at(macro.parameters[i]);
      const auto value = SelectValue(
          provided[i], state, [&](State &) { return original; },
          [&](State &branch) {
            return Expression(macro.defaults[i - first_default], branch);
          });
      state.locals[macro.parameters[i]] = value;
    }
    // Defaults use module lookup; only the body shadows these closed roots.
    // Keep module_locals and captured namespace slots for transitive callees.
    for (const auto &root : captures.closed_local_roots) {
      state.bindings.erase(root);
      state.locals.erase(root);
    }
    EmitNodes(macro.body, state);
    FlushOutput(state);
    std::vector<std::string> values{FinishBuffer(state.output)},
        types{"buffer"};
    NamespaceValues(NamespaceSubset(state, captures.effects), &values, &types);
    Line("func.return " + Join(values) + " : " + Join(types));
    --indent_;
    Line("}");
    FinishFunctionOperands();
    environment_ = saved_environment;
    worker_values_ = std::move(saved_workers);
    loops_ = std::move(saved_loops);
    in_macro_ = false;
    current_macro_.clear();
  }
  Value Function(const Expr &expr, State &state) {
    if (!expr.args.empty() && expr.args[0].kind == Expr::Kind::Name &&
        macros_.count(expr.args[0].text))
      return MacroCall(expr, state);
    if (!expr.args.empty() && expr.args[0].kind == Expr::Kind::GetAttr) {
      const auto &method = expr.args[0];
      for (size_t i = 1; i < expr.keywords.size(); ++i)
        if (!KeywordAt(expr, i).empty()) {
          Fail(expr.offset,
               "method keyword arguments are not supported: " + method.text);
          return Undefined();
        }
      const auto subject = Expression(method.args[0], state);
      // Undefined fails attribute lookup before call arguments are evaluated;
      // other nonstrings reach the ordinary method/type failure after them.
      if (method.text == "replace")
        Require(Compare("ne", subject.kind, I64(7)),
                Literal("cannot access a member of Undefined"));
      std::vector<Value> args;
      for (size_t i = 1; i < expr.args.size(); ++i)
        args.push_back(Expression(expr.args[i], state));
      if (method.text == "replace" && (args.size() == 2 || args.size() == 3)) {
        if (args.size() == 2)
          args.push_back({Literal("-1"), I64(1), KnownKind::Integer});
        return Replace(subject, args, true);
      }
      if (method.text == "items" && args.empty()) {
        if (items_expression_ != &expr) {
          Fail(expr.offset,
               "items views are supported only as immediate loop iterables");
          return Undefined();
        }
        return TupleResult(Pair("jinja.items",
                                {Data(subject), subject.kind, Bool(false)},
                                {"buffer", "i64", "i1"}),
                           subject);
      }
      if ((method.text == "startswith" || method.text == "endswith") &&
          args.size() == 1)
        return Boolean(
            Call("jinja." + method.text,
                 {Data(subject), subject.kind, Data(args[0]), args[0].kind},
                 {"buffer", "i64", "buffer", "i64"}, "i1"));
      if (method.text == "split" && args.size() == 1) {
        auto result =
            Pair("jinja.split",
                 {Data(subject), subject.kind, Data(args[0]), args[0].kind},
                 {"buffer", "i64", "buffer", "i64"});
        SetKnownResultKind(result, KnownKind::List);
        return result;
      }
      if ((method.text == "strip" || method.text == "lstrip" ||
           method.text == "rstrip") &&
          args.size() <= 1) {
        const auto chars = args.empty()
                               ? Value{Literal(""), I64(6), KnownKind::None}
                               : args[0];
        auto result =
            Pair("jinja.strip",
                 {Data(subject), subject.kind, Data(chars), chars.kind,
                  Bool(method.text != "rstrip"), Bool(method.text != "lstrip")},
                 {"buffer", "i64", "buffer", "i64", "i1", "i1"});
        SetKnownResultKind(result, KnownKind::String);
        return result;
      }
      if (method.text == "get" && (args.size() == 1 || args.size() == 2)) {
        const auto fallback = args.size() == 2
                                  ? args[1]
                                  : Value{Literal(""), I64(6), KnownKind::None};
        auto result = Pair("jinja.mapping_get",
                           {Data(subject), subject.kind, Data(args[0]),
                            args[0].kind, Data(fallback), fallback.kind},
                           {"buffer", "i64", "buffer", "i64", "buffer", "i64"});
        result.tuple_data = subject.tuple_data || fallback.tuple_data;
        return result;
      }
      Fail(expr.offset, "unsupported method or arguments: " + method.text);
      return Undefined();
    }
    if (expr.args.empty() || expr.args[0].kind != Expr::Kind::Name) {
      Fail(expr.offset, "only declared template builtins can be called");
      return Undefined();
    }
    const auto &name = expr.args[0].text;
    if (name == "range") {
      Fail(expr.offset,
           "range values are supported only as immediate loop iterables");
      return Undefined();
    }
    for (size_t i = 1; i < expr.keywords.size(); ++i) {
      const auto keyword = KeywordAt(expr, i);
      if (!keyword.empty() &&
          !((name == "raise_exception" && keyword == "message") ||
            (name == "strftime_now" && keyword == "format"))) {
        Fail(expr.offset, "unsupported keyword argument to " + name + ": " +
                              std::string(keyword));
        return Undefined();
      }
    }
    if (name == "raise_exception" && expr.args.size() == 2) {
      const auto diagnostic = ToString(Expression(expr.args[1], state));
      Require(Bool(false), diagnostic);
      return Undefined();
    }
    if (name == "strftime_now" && expr.args.size() == 2 &&
        expr.args[1].kind == Expr::Kind::String) {
      const auto capability = Name(name, state, expr.offset);
      Require(Compare("eq", capability.kind, I64(8)),
              Literal("strftime_now is undefined"));
      const Value object{Data(capability), I64(2), KnownKind::Mapping};
      const auto format = Get(object, Literal("format"));
      const auto expected = String(expr.args[1].text);
      const auto valid =
          Call("jinja.equal",
               {Data(format), format.kind, Data(expected), expected.kind},
               {"buffer", "i64", "buffer", "i64"}, "i1");
      Require(valid, Literal("unsupported supplied date format"));
      auto result = Get(object, Literal("result"));
      Require(Compare("eq", result.kind, I64(0)),
              Literal("supplied date result must be a string"));
      SetKnownResultKind(result, KnownKind::String);
      return result;
    }
    Fail(expr.offset, "unsupported call or arguments: " + name);
    return Undefined();
  }

  static bool AppendIntegerJson(std::string_view text, bool negate,
                                std::string &json) {
    const bool negative = !text.empty() && text.front() == '-';
    if (negative)
      text.remove_prefix(1);
    // Owned ASTs can be supplied without the source parser. Keep the runtime
    // serializer for tokens it would need to reject or normalize.
    if (text.empty() || (text.size() > 1 && text.front() == '0') ||
        (negative && negate) ||
        !std::all_of(text.begin(), text.end(),
                     [](char c) { return c >= '0' && c <= '9'; }))
      return false;
    if ((negative || negate) && text != "0")
      json += '-';
    json += text;
    return true;
  }
  bool AppendLiteralJson(const Expr &expr, std::string &json,
                         bool &tuple_data) {
    using Kind = Expr::Kind;
    switch (expr.kind) {
    case Kind::String:
      if (internal::Utf8PrefixLength(expr.text) != expr.text.size())
        return false;
      json += internal::QuoteJsonString(expr.text, /*short_controls=*/true);
      return true;
    case Kind::Integer:
      return AppendIntegerJson(expr.text, false, json);
    case Kind::Floating: {
      const auto spelling = FloatingSpelling(expr.text, expr.offset);
      json += spelling;
      return !spelling.empty();
    }
    case Kind::Boolean:
      json += expr.text == "true" || expr.text == "True" ? "true" : "false";
      return true;
    case Kind::None:
      json += "null";
      return true;
    case Kind::Unary: {
      if (expr.args.size() != 1 || (expr.text != "-" && expr.text != "+"))
        return false;
      const auto &arg = expr.args.front();
      if (arg.kind == Kind::Integer)
        return AppendIntegerJson(arg.text, expr.text == "-", json);
      if (arg.kind != Kind::Floating)
        return false;
      const auto spelling = FloatingSpelling(
          expr.text == "-" ? "-" + arg.text : arg.text, arg.offset);
      json += spelling;
      return !spelling.empty();
    }
    case Kind::List:
    case Kind::Tuple:
    case Kind::Dict: {
      const bool mapping = expr.kind == Kind::Dict;
      tuple_data |= expr.kind == Kind::Tuple;
      json += mapping ? '{' : '[';
      for (size_t i = 0; i < expr.args.size(); ++i) {
        if (mapping && i % 2 == 0 && expr.args[i].kind != Kind::String)
          return false;
        if (i > 0)
          json += mapping && i % 2 ? ": " : ", ";
        if (!AppendLiteralJson(expr.args[i], json, tuple_data))
          return false;
      }
      json += mapping ? '}' : ']';
      return true;
    }
    default:
      return false;
    }
  }

  Value Collection(const Expr &expr, State &state) {
    const bool mapping = expr.kind == Expr::Kind::Dict;
    const auto kind = mapping                          ? KnownKind::Mapping
                      : expr.kind == Expr::Kind::Tuple ? KnownKind::Tuple
                                                       : KnownKind::List;
    bool tuple_data = expr.kind == Expr::Kind::Tuple;
    // Decision captures can specialize an otherwise literal child.
    if (decision_facts_.empty()) {
      std::string literal;
      if (AppendLiteralJson(expr, literal, tuple_data))
        return {Literal(literal), I64(mapping ? 2 : 3), kind, tuple_data};
      if (failed_)
        return Undefined();
      tuple_data = expr.kind == Expr::Kind::Tuple;
    }
    auto json = AppendBuffer(EmptyBuffer(), Literal(mapping ? "{" : "["));
    for (size_t i = 0; i < expr.args.size(); ++i) {
      if (mapping && i % 2 == 0 && expr.args[i].kind != Expr::Kind::String) {
        Fail(expr.args[i].offset, "mapping literals require string keys");
        return Undefined();
      }
      if (i > 0)
        json = AppendBuffer(json, Literal(mapping && i % 2 ? ": " : ", "));
      const auto value = Expression(expr.args[i], state);
      tuple_data = tuple_data || value.tuple_data;
      const auto serialized =
          Call("jinja.tojson", {Data(value), value.kind, I64(-1)},
               {"buffer", "i64", "i64"}, "buffer");
      json = AppendBuffer(json, serialized);
    }
    json = AppendBuffer(json, Literal(mapping ? "}" : "]"));
    return {FinishBuffer(json), I64(mapping ? 2 : 3), kind, tuple_data};
  }

  static void Assigned(const std::vector<Node> &nodes,
                       std::set<std::string> *names) {
    for (const auto &node : nodes) {
      if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
          node.text.find('.') == std::string::npos && !Constructor(node))
        names->insert(node.text);
      if (node.kind == Node::Kind::If) {
        Assigned(node.body, names);
        Assigned(node.otherwise, names);
      }
    }
  }

  void EmitIf(const Node &node, State &state) {
    const auto condition = Condition(node.expression, state);
    EmitIf(node, node.otherwise, condition, state);
  }

  void EmitIf(const Node &node, const std::vector<Node> &otherwise,
              const std::string &condition, State &state) {
    FlushOutput(state);
    Prebind(node.body, state);
    Prebind(otherwise, state);
    std::set<std::string> names;
    Assigned(node.body, &names);
    Assigned(otherwise, &names);
    for (auto it = names.begin(); it != names.end();)
      if (state.bindings.count(*it))
        it = names.erase(it);
      else
        ++it;
    for (const auto &name : names)
      if (!state.locals.count(name))
        state.locals[name] = Name(name, state, node.offset, false);
    State yes = state, no = state;
    std::vector<std::string> outputs, types;
    if (TextOutput(state)) {
      outputs.push_back(Fresh());
      outputs.push_back(Fresh());
      types.push_back("buffer");
      types.push_back("offset");
    }
    std::map<std::string, Value> results;
    for (const auto &name : names) {
      Value result{Fresh(), Fresh()};
      outputs.push_back(result.data);
      outputs.push_back(result.kind);
      types.push_back("buffer");
      types.push_back("i64");
      results[name] = result;
    }
    const bool pair_output = PairOutput(state);
    const auto pair_begin = outputs.size();
    if (pair_output)
      for (int i = 0; i != 3; ++i) {
        outputs.push_back(Fresh());
        types.push_back("i64");
      }
    const auto yes_body = CaptureBranch([&] { EmitNodes(node.body, yes); });
    const auto no_body = CaptureBranch([&] { EmitNodes(otherwise, no); });
    const auto changed = ChangedNamespaces(state, yes, no);
    auto merged =
        NamespaceResults(NamespaceSubset(state, changed), &outputs, &types);
    Line(ResultAssignment(outputs) + "scf.if " + condition + " -> (" +
         Join(types) + ") {");
    ++indent_;
    body_ << yes_body;
    Yield(yes, names, types, changed);
    --indent_;
    Line("} else {");
    ++indent_;
    body_ << no_body;
    Yield(no, names, types, changed);
    --indent_;
    Line("}");
    if (TextOutput(state))
      SetOutput(state, {outputs[0], outputs[1]});
    if (pair_output) {
      state.pair_first = outputs[pair_begin];
      state.pair_second = outputs[pair_begin + 1];
      state.pair_count = outputs[pair_begin + 2];
    }
    if (const auto regions = closed_region_roots_.find(&node);
        regions != closed_region_roots_.end()) {
      const auto restore = [&](State &branch,
                               const std::set<std::string> &roots) {
        for (const auto &root : roots) {
          const auto incoming = state.bindings.find(root);
          if (incoming == state.bindings.end())
            branch.bindings.erase(root);
          else
            branch.bindings[root] = incoming->second;
        }
      };
      restore(yes, regions->second.first);
      restore(no, regions->second.second);
    }
    if (yes.bindings != no.bindings)
      Fail(node.offset,
           "conditional namespace aliases have ambiguous identity");
    state.bindings = yes.bindings;
    MergeNamespaces(state, std::move(merged), yes, no);
    for (auto &[name, result] : results) {
      result.known = MergeKind(yes.locals.at(name), no.locals.at(name));
      result.tuple_data =
          yes.locals.at(name).tuple_data || no.locals.at(name).tuple_data;
      for (const auto *branch : {&yes, &no}) {
        const auto external =
            external_values_.find(branch->locals.at(name).data);
        if (external != external_values_.end())
          external_values_[result.data] = external->second;
      }
      state.locals[name] = result;
      if (state.module_frame)
        state.module_locals[name] = result;
    }
  }

  void Yield(State &state, const std::set<std::string> &names,
             const std::vector<std::string> &types,
             const std::set<size_t> &changed) {
    FlushOutput(state);
    std::vector<std::string> values, output_types;
    OutputValues(state, &values, &output_types);
    for (const auto &name : names) {
      const auto &value = state.locals.at(name);
      values.push_back(Data(value));
      values.push_back(value.kind);
    }
    if (PairOutput(state)) {
      values.push_back(state.pair_first);
      values.push_back(state.pair_second);
      values.push_back(state.pair_count);
    }
    std::vector<std::string> namespace_types;
    NamespaceValues(NamespaceSubset(state, changed), &values, &namespace_types);
    EmitYield(values, types);
  }

  void EmitLoop(const Node &node, State &state) {
    const auto comma = node.text.find(',');
    const std::vector<std::string> targets =
        comma == std::string::npos
            ? std::vector<std::string>{node.text}
            : std::vector<std::string>{node.text.substr(0, comma),
                                       node.text.substr(comma + 1)};
    for (const auto &target : targets)
      if (Reserved(target) || macros_.count(target)) {
        Fail(node.offset,
             "loop assignment to reserved template builtin: " + node.text);
        return;
      }
    const auto *previous_items = items_expression_;
    const bool items_rows =
        (node.expression.kind == Expr::Kind::Filter &&
         (node.expression.text == "items" ||
          node.expression.text == "dictsort")) ||
        (node.expression.kind == Expr::Kind::Call &&
         !node.expression.args.empty() &&
         node.expression.args[0].kind == Expr::Kind::GetAttr &&
         node.expression.args[0].text == "items");
    const auto &iterable = node.expression;
    const bool range = iterable.kind == Expr::Kind::Call &&
                       !iterable.args.empty() &&
                       iterable.args[0].kind == Expr::Kind::Name &&
                       iterable.args[0].text == "range";
    Value sequence;
    std::string count, range_start, range_step, members;
    if (range) {
      if (iterable.args.size() < 2 || iterable.args.size() > 4 ||
          std::any_of(iterable.keywords.begin(), iterable.keywords.end(),
                      [](const auto &keyword) { return !keyword.empty(); })) {
        Fail(iterable.offset,
             "range requires one to three positional arguments");
        return;
      }
      // Call arguments all execute before range's own type/bounds checks.
      std::vector<Value> arguments;
      for (size_t i = 1; i < iterable.args.size(); ++i)
        arguments.push_back(Expression(iterable.args[i], state));
      std::vector<std::string> integers;
      for (const auto &argument : arguments)
        integers.push_back(argument.native_integer.empty()
                               ? Call("jinja.range_integer",
                                      {Data(argument), argument.kind},
                                      {"buffer", "i64"}, "i64")
                               : ToInteger(argument));
      range_start = integers.size() == 1 ? I64(0) : integers[0];
      const auto stop = integers.size() == 1 ? integers[0] : integers[1];
      range_step = integers.size() == 3 ? integers[2] : I64(1);
      count = Call("jinja.range_count", {range_start, stop, range_step},
                   {"i64", "i64", "i64"}, "i64");
    } else {
      items_expression_ = &node.expression;
      const auto input = Expression(node.expression, state);
      items_expression_ = previous_items;
      if (input.known == KnownKind::List) {
        // Typed producers already establish array storage. Reuse its member
        // table for every row instead of generic indexing reparsing the array.
        sequence = input;
        members = Fresh();
        const auto type = Fresh();
        count = Fresh();
        declarations_["members"] =
            "func.decl import(\"json\") @members(%value: buffer) -> (buffer, i32, i64)";
        Line(members + ", " + type + ", " + count + " = func.call @members(" +
             Data(sequence) + ") : (buffer) -> (buffer, i32, i64)");
      } else {
        sequence =
            TupleResult(Pair("jinja.iteration", {Data(input), input.kind},
                             {"buffer", "i64"}),
                        input);
        count = Call("jinja.length", {Data(sequence), sequence.kind},
                     {"buffer", "i64"}, "i64");
      }
    }
    const auto nonnegative = Compare("sge", count, I64(0));
    const auto fits = Compare("sle", count, I64(2147483647)), valid = Fresh();
    Line(valid + " = scalar.andi " + nonnegative + ", " + fits + " : i1");
    Require(valid, Literal("template sequence exceeds native index extent"));
    const auto bounded = Fresh(), extent = Fresh();
    Line(bounded + " = scalar.assume " + count + " [range(" + count +
         ", 0, 2147483647)] : i64");
    Line(extent + " = index.cast " + bounded + " : i64 to index");
    const auto zero = Fresh(), one = Fresh();
    Line(zero + " = index.constant 0 : index");
    Line(one + " = index.constant 1 : index");
    FlushOutput(state);
    const auto position = Fresh();
    BufferBuilder prior, output;
    std::vector<std::string> outputs, types, header;
    if (TextOutput(state)) {
      prior = {Fresh(), Fresh()};
      output = {Fresh(), Fresh()};
      outputs = {output.buffer, output.used};
      types = {"buffer", "offset"};
      header = {prior.buffer + " = " + state.output.buffer + " : buffer",
                prior.used + " = " + state.output.used + " : offset"};
    }
    std::map<size_t, std::vector<std::string>> namespace_headers;
    std::map<size_t, std::vector<std::pair<std::string, std::string>>> operands;
    const bool track_accepted = node.predicate && !node.otherwise.empty();
    std::string accepted, prior_accepted;
    if (track_accepted) {
      accepted = Fresh();
      prior_accepted = Fresh();
    }
    State inner = state;
    inner.module_frame = false;
    inner.selector_output = false;
    for (auto &[id, object] : inner.namespaces) {
      const auto &initial = state.namespaces.at(id);
      object.present = Fresh();
      // Constructors may run in any iteration; fields are conservatively typed
      // at the loop header rather than assuming the initial value's category.
      object.known_present = -1;
      auto &entries = namespace_headers[id];
      auto &aliases = operands[id];
      entries.push_back(object.present + " = " + initial.present + " : i1");
      aliases.emplace_back(object.present, initial.present);
      for (auto &[field, value] : object.fields) {
        const auto &start = initial.fields.at(field);
        value = {Fresh(), Fresh(), KnownKind::Unknown, start.tuple_data};
        // Materialize once, in the original outer header order, before capture.
        const auto data = Data(start);
        entries.push_back(value.data + " = " + data + " : buffer");
        entries.push_back(value.kind + " = " + start.kind + " : i64");
        aliases.emplace_back(value.data, data);
        aliases.emplace_back(value.kind, start.kind);
      }
    }
    const auto accepted_initial = track_accepted ? Bool(false) : "";
    // Compare against the complete provisional header, before iteration-local
    // constructor resets. Capturing once preserves lowering and side effects.
    const State incoming = inner;
    std::set<size_t> changed;
    // Loop lookups belong to one runtime iteration, even for an outer subject.
    auto outer_lookups = std::move(nested_lookups_);
    nested_lookups_.clear();
    const auto body = CaptureBranch([&] {
      const auto ordinal = Fresh();
      Line(ordinal + " = index.cast " + position + " : index to i64");
      // A loop has a fresh local frame each iteration. A conditionally untaken
      // constructor must not retain the previous iteration's namespace
      // presence.
      ResetLoopNamespaces(node.body, inner);
      if (TextOutput(inner))
        SetOutput(inner, prior);
      Loop iteration{sequence,    ordinal,    count,  false,
                     range_start, range_step, members};
      auto row = LoopRow(iteration, ordinal);
      if (targets.size() == 1) {
        row.tuple_data = row.tuple_data || items_rows;
        inner.bindings.erase(targets[0]);
        inner.locals[targets[0]] = row;
      } else {
        const auto view =
            Pair("jinja.iteration", {Data(row), row.kind}, {"buffer", "i64"});
        const auto length = Call("jinja.length", {Data(view), view.kind},
                                 {"buffer", "i64"}, "i64");
        Require(Compare("eq", length, I64(2)),
                Literal("loop pair unpack requires exactly two values"));
        for (size_t i = 0; i < 2; ++i) {
          inner.bindings.erase(targets[i]);
          inner.locals[targets[i]] =
              TupleResult(Pair("jinja.index", {Data(view), view.kind, I64(i)},
                               {"buffer", "i64", "i64"}),
                          row);
        }
      }
      iteration.sequence.tuple_data =
          iteration.sequence.tuple_data || items_rows;
      std::string any_accepted;
      if (node.predicate) {
        const auto condition = Condition(*node.predicate, inner);
        iteration.filtered = true;
        loops_.push_back(iteration);
        EmitIf(node, {}, condition, inner);
        if (track_accepted) {
          any_accepted = Fresh();
          Line(any_accepted + " = scalar.ori " + prior_accepted + ", " +
               condition + " : i1");
        }
      } else {
        loops_.push_back(iteration);
        EmitNodes(node.body, inner);
      }
      loops_.pop_back();
      FlushOutput(inner);
      std::vector<std::string> yields, yield_types;
      OutputValues(inner, &yields, &yield_types);
      changed = ChangedNamespaces(incoming, inner, inner);
      NamespaceValues(NamespaceSubset(inner, changed), &yields, &yield_types);
      if (track_accepted) {
        yields.push_back(any_accepted);
        yield_types.push_back("i1");
      }
      EmitYield(yields, yield_types);
    });
    nested_lookups_ = std::move(outer_lookups);
    auto merged =
        NamespaceResults(NamespaceSubset(state, changed), &outputs, &types);
    std::map<std::string, std::string> aliases;
    for (const auto &[id, entries] : namespace_headers) {
      if (changed.count(id)) {
        header.insert(header.end(), entries.begin(), entries.end());
      } else {
        for (const auto &[provisional, outer] : operands.at(id))
          aliases.emplace(provisional.substr(1), outer.substr(1));
      }
    }
    if (track_accepted) {
      outputs.push_back(accepted);
      types.push_back("i1");
      header.push_back(prior_accepted + " = " + accepted_initial + " : i1");
    }
    Line(ResultAssignment(outputs) + "scf.for " + position + " = [" + zero +
         " to " + extent + " step " + one + "](" + Join(header) + ") -> (" +
         Join(types) + ") {");
    // Nested captures have already rebound their own omitted arguments; this
    // outer rewrite composes those aliases, including shape/assume operands.
    body_ << internal::RewriteSymbols(body, aliases, '%');
    Line("}");
    if (TextOutput(state))
      SetOutput(state, output);
    MergeNamespaces(state, std::move(merged), state, inner);
    if (!node.otherwise.empty()) {
      const auto empty =
          track_accepted ? Not(accepted) : Compare("eq", count, I64(0));
      if (!TextOutput(state)) {
        // Loop-else owns a local scope. Merge namespace effects, without the
        // binding/local joins of a statement if: aliases created only here
        // must not escape into the enclosing frame.
        State branch = state;
        branch.module_frame = false;
        branch.selector_output = false;
        const auto body =
            CaptureBranch([&] { EmitNodes(node.otherwise, branch); });
        const auto changed = ChangedNamespaces(state, branch, state);
        std::vector<std::string> outputs, types;
        auto merged =
            NamespaceResults(NamespaceSubset(state, changed), &outputs, &types);
        Line(ResultAssignment(outputs) + "scf.if " + empty + " -> (" +
             Join(types) + ") {");
        ++indent_;
        body_ << body;
        std::vector<std::string> yes_values, yes_types;
        NamespaceValues(NamespaceSubset(branch, changed), &yes_values,
                        &yes_types);
        EmitYield(yes_values, yes_types);
        --indent_;
        Line("} else {");
        ++indent_;
        std::vector<std::string> no_values, no_types;
        NamespaceValues(NamespaceSubset(state, changed), &no_values, &no_types);
        EmitYield(no_values, no_types);
        --indent_;
        Line("}");
        MergeNamespaces(state, std::move(merged), branch, state);
        return;
      }
      BufferBuilder otherwise_output{Fresh(), Fresh()};
      SelectBranches(
          empty, state, {otherwise_output.buffer, otherwise_output.used},
          {"buffer", "offset"},
          [&](State &branch) {
            branch.module_frame = false;
            branch.selector_output = false;
            EmitNodes(node.otherwise, branch);
            FlushOutput(branch);
            return std::vector<std::string>{branch.output.buffer,
                                            branch.output.used};
          },
          [](State &branch) {
            return std::vector<std::string>{branch.output.buffer,
                                            branch.output.used};
          });
      SetOutput(state, std::move(otherwise_output));
    }
  }

  bool PairOutput(const State &state) const {
    return selector_ && !in_macro_ && state.selector_output;
  }

  void EmitNodes(const std::vector<Node> &nodes, State &state) {
    for (const auto &node : nodes) {
      if (failed_)
        return;
      switch (node.kind) {
      case Node::Kind::Text:
        if (!node.text.empty())
          AppendOutput(state, Literal(node.text));
        break;
      case Node::Kind::Output:
        if (PairOutput(state) && node.expression.kind == Expr::Kind::List) {
          if (node.expression.args.size() != 2) {
            Fail(node.offset, "selector output must be an integer pair");
            break;
          }
          std::string *results[] = {&state.pair_first, &state.pair_second};
          for (size_t i = 0; i != 2; ++i) {
            const auto &value = node.expression.args[i];
            int64_t scalar = 0;
            const auto parsed =
                std::from_chars(value.text.data(),
                                value.text.data() + value.text.size(), scalar);
            if (value.kind != Expr::Kind::Integer || parsed.ec != std::errc{} ||
                parsed.ptr != value.text.data() + value.text.size()) {
              Fail(value.offset,
                   "selector results require i64 integer literals");
              break;
            }
            *results[i] = I64(scalar);
          }
          const auto count = Fresh();
          Line(count + " = scalar.addi " + state.pair_count + ", " + I64(1) +
               " : i64");
          state.pair_count = count;
        } else {
          const auto text = ToString(Expression(node.expression, state));
          if (TextOutput(state))
            AppendOutput(state, text);
        }
        break;
      case Node::Kind::Set:
        if (node.text.find('.') != std::string::npos) {
          const auto dot = node.text.find('.');
          const auto name = node.text.substr(0, dot),
                     field = node.text.substr(dot + 1);
          if (!state.bindings.count(name)) {
            Fail(node.offset, "field assignment requires a namespace binding");
            break;
          }
          const auto value = Expression(node.expression, state);
          if (value.tuple_data) {
            Fail(
                node.offset,
                "tuple-derived namespace fields are outside the supported list domain");
            break;
          }
          auto &object = state.namespaces.at(state.bindings.at(name));
          Require(object.present,
                  Literal("field assignment requires a defined namespace"));
          object.fields[field] = value;
          break;
        }
        if (macros_.count(node.text) || Reserved(node.text)) {
          Fail(node.offset,
               "assignment to reserved template builtin: " + node.text);
          break;
        }
        if (Constructor(node)) {
          std::map<std::string, Value> fields;
          for (size_t i = 1; i < node.expression.args.size(); ++i) {
            const auto keyword = KeywordAt(node.expression, i);
            if (keyword.empty()) {
              Fail(node.offset, "namespace constructors require named fields");
              break;
            }
            auto &field = fields[std::string(keyword)];
            field = Expression(node.expression.args[i], state);
            if (field.tuple_data)
              Fail(
                  node.offset,
                  "tuple-derived namespace fields are outside the supported list domain");
          }
          if (!state.locals.count(node.text)) {
            if (closed_region_constructors_.count(&node)) {
              // This proved constructor has now executed. Loop presence phis
              // may need a fallback slot, but cannot observe its value.
              state.locals[node.text] = Undefined();
            } else {
              const auto previous = state.bindings.find(node.text);
              if (previous == state.bindings.end())
                state.locals[node.text] =
                    Name(node.text, state, node.offset, false);
            }
          }
          state.bindings[node.text] = NamespaceId(node);
          auto &object = state.namespaces.at(NamespaceId(node));
          object.present = Bool(true);
          object.known_present = 1;
          object.may_read_external_fallback = false;
          for (auto &[field, value] : object.fields)
            value = Undefined();
          for (const auto &[field, value] : fields)
            object.fields[field] = value;
        } else if (node.expression.kind == Expr::Kind::Name &&
                   state.bindings.count(node.expression.text)) {
          state.bindings[node.text] = state.bindings.at(node.expression.text);
          state.locals[node.text] = state.locals.at(node.expression.text);
        } else {
          const auto value = Expression(node.expression, state);
          if (state.bindings.count(node.text)) {
            Fail(node.offset,
                 "namespace and JSON rebinding has ambiguous identity");
            break;
          }
          state.locals[node.text] = value;
        }
        if (state.module_frame && state.locals.count(node.text))
          state.module_locals[node.text] = state.locals.at(node.text);
        break;
      case Node::Kind::Capture: {
        if (Reserved(node.text) || macros_.count(node.text)) {
          Fail(node.offset,
               "assignment to reserved template builtin: " + node.text);
          break;
        }
        if (state.bindings.count(node.text)) {
          Fail(node.offset,
               "namespace and JSON rebinding has ambiguous identity");
          break;
        }
        FlushOutput(state);
        State inner = state;
        StartOutput(inner);
        inner.module_frame = false;
        inner.selector_output = false;
        EmitNodes(node.body, inner);
        state.namespaces = std::move(inner.namespaces);
        FlushOutput(inner);
        state.locals[node.text] = {FinishBuffer(inner.output), I64(0),
                                   KnownKind::String};
        if (state.module_frame)
          state.module_locals[node.text] = state.locals.at(node.text);
        break;
      }
      case Node::Kind::Macro:
        state.defined_macros.insert(node.text);
        break;
      case Node::Kind::Generation: {
        State inner = state;
        inner.module_frame = false;
        EmitNodes(node.body, inner);
        FlushOutput(inner);
        SetOutput(state, std::move(inner.output));
        state.pair_first = inner.pair_first;
        state.pair_second = inner.pair_second;
        state.pair_count = inner.pair_count;
        state.namespaces = std::move(inner.namespaces);
        break;
      }
      case Node::Kind::If:
        EmitIf(node, state);
        break;
      case Node::Kind::For:
        EmitLoop(node, state);
        break;
      }
    }
  }

  std::string_view source_;
  Diagnostic *diagnostic_ = nullptr;
  bool selector_ = false;
  LoweringProduct product_ = LoweringProduct::Renderer;
  std::string symbol_suffix_;
  std::string pair_entrypoint_;
  std::string pair_symbol_prefix_;
  const AdaptationWorkerBindings *worker_bindings_ = nullptr;
  const CompletionWorkerBindings *completion_bindings_ = nullptr;
  std::map<std::string, Value> completion_fields_;
  const CompactDecisionProgram *decisions_ = nullptr;
  std::vector<std::pair<const Expr *, std::string>> decision_facts_;
  std::string decision_table_;
  std::map<std::string, Value> worker_values_;
  bool failed_ = false;
  bool uses_casing_ = false;
  bool uses_collections_ = false;
  size_t next_ = 0;
  unsigned indent_ = 0;
  Value environment_;
  std::vector<Loop> loops_;
  std::map<std::string, std::string> literals_;
  std::map<std::string, std::string> declarations_;
  std::map<const Node *, size_t> namespace_ids_;
  std::vector<const Node *> namespace_nodes_;
  std::map<size_t, std::set<std::string>> namespace_fields_;
  std::map<std::string, const Node *> macros_;
  std::map<std::string, std::set<std::string>> macro_calls_;
  struct MacroCaptures {
    std::set<std::string> values, closed_local_roots, workers;
    std::set<size_t> namespaces, effects, local_namespaces;
    bool may_write = false;
  };
  std::map<std::string, MacroCaptures> macro_captures_;
  std::set<std::string> module_names_;
  std::map<std::string, size_t> module_bindings_;
  std::set<const Node *> closed_region_constructors_;
  std::map<const Node *,
           std::pair<std::set<std::string>, std::set<std::string>>>
      closed_region_roots_;
  bool in_macro_ = false;
  bool canonical_macros_ = false;
  std::string current_macro_;
  std::set<std::string> called_macros_, external_bindings_, protected_bindings_;
  std::map<std::string, std::set<std::string>> macro_external_bindings_,
      macro_protected_bindings_;
  std::map<std::string, std::string> external_values_;
  const Expr *items_expression_ = nullptr;
  std::map<std::tuple<std::string, std::string, std::string>, Value>
      nested_lookups_;
  struct FunctionOperands {
    size_t insertion = 0;
    int indent = 0;
    std::map<int64_t, std::string> integers;
    std::map<bool, std::string> booleans;
    std::map<std::string, std::string> literals;
    std::string prelude;
  } function_operands_;
  std::ostringstream body_;
};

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
        const auto concrete = FragmentSource(fragment);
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
