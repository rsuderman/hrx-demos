// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_LOWERING_CONTEXT_H_
#define HRX_SOLUTIONS_LIB_JINJA_LOWERING_CONTEXT_H_

#include "lib/jinja/analysis.h"
#include "lib/jinja/compiler.h"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace hrx::jinja::internal {

inline constexpr std::string_view kMacroPrefix = "jinja.fragment.";

std::string FragmentSource(const GeneratedMacroFragment &fragment);

// The serialized runtime value tags span native JSON values plus Jinja's
// Undefined and Callable. KnownKind records a separate lowering-time fact.
enum class ValueTag : int64_t {
  String = 0,
  Number = 1,
  Mapping = 2,
  List = 3,
  True = 4,
  False = 5,
  None = 6,
  Undefined = 7,
  Callable = 8,
};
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
inline KnownKind MergeKind(const Value &a, const Value &b) {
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

// Restores lowering state when leaving a function or captured region.
template <typename T> class ScopedValue {
public:
  explicit ScopedValue(T &slot, T replacement = {})
      : slot_(slot), saved_(std::exchange(slot, std::move(replacement))) {}
  ScopedValue(const ScopedValue &) = delete;
  ScopedValue &operator=(const ScopedValue &) = delete;
  ~ScopedValue() { slot_ = std::move(saved_); }

private:
  T &slot_;
  T saved_;
};

class LoopScope {
public:
  LoopScope(std::vector<Loop> &stack, Loop iteration) : stack_(stack) {
    stack_.push_back(std::move(iteration));
  }
  LoopScope(const LoopScope &) = delete;
  LoopScope &operator=(const LoopScope &) = delete;
  ~LoopScope() { stack_.pop_back(); }

private:
  std::vector<Loop> &stack_;
};

// A lowering pass owns these summaries for the lifetime of one immutable AST.
class MacroRootObservations {
public:
  void Add(const std::string &name, std::set<std::string> roots);
  bool Observes(const std::string &name, const std::string &root,
                const std::map<std::string, std::set<std::string>> &calls);

private:
  std::map<std::string, std::set<std::string>> direct_;
  std::map<std::pair<std::string, std::string>, bool> reachable_;
};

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
           const MacroAnalysis *source_macros = nullptr);

private:
  void EmitCompactDecision(State &state);
  void RecordExternal(const std::string &name);
  void RecordProtected(const std::string &name);
  void UseExternal(const Value &value);
  Value External(const std::string &name, bool used, size_t offset);
  size_t WorkerIndex(const std::string &name) const;
  void BindWorker(size_t role, const std::string &value,
                  const std::string &present = {});

  std::string BufferPresent(const std::string &buffer);
  void BindCompletionOptional(const std::string &field,
                              const std::string &buffer,
                              const std::string &present);
  Value CompletionField(const std::string &field);
  bool CompletionRoot(const Expr &e) const;

  std::string EntryPoint() const;
  std::string SymbolPrefix() const;
  std::string Fresh();
  void Line(const std::string &line);
  // Lower each arm once before choosing its namespace result signature.
  // Buffered instructions remain inside that arm in the generated program.
  template <typename Emit> std::string CaptureBranch(Emit emit) {
    ScopedValue body(body_);
    ScopedValue indent(indent_, indent_ + 1);
    ScopedValue lookups(nested_lookups_, nested_lookups_);
    emit();
    return body_.str();
  }
  void Fail(size_t offset, const std::string &message);
  void BeginFunctionOperands();
  void FinishFunctionOperands();
  void OperandLine(const std::string &line);
  std::string I64(int64_t value);
  std::string Tag(ValueTag tag) { return I64(static_cast<int64_t>(tag)); }
  std::string Bool(bool value);
  std::string Literal(std::string_view bytes);
  Value Undefined();
  Value String(std::string_view text);
  Value Boolean(std::string condition);
  Value Integer(const std::string &scalar);
  Value IntegerLiteral(std::string_view text);
  std::string FloatingSpelling(std::string_view text, size_t offset);
  Value FloatingLiteral(std::string_view text, size_t offset);
  std::string Call(const std::string &name,
                   const std::vector<std::string> &arguments,
                   const std::vector<std::string> &types,
                   const std::string &result_type);
  Value Pair(const std::string &name, const std::vector<std::string> &arguments,
             const std::vector<std::string> &types);
  void SetKnownResultKind(Value &value, KnownKind known);
  static std::string Join(const std::vector<std::string> &values);
  void Declare(const std::string &name, const std::vector<std::string> &types,
               const std::vector<std::string> &results);
  std::string Data(const Value &value);
  std::string Truth(Value value);
  std::string ToString(Value value);
  std::string ToInteger(Value value);
  std::string Concat(const std::string &left, const std::string &right);
  static bool NativeOutput(const std::vector<Node> &nodes, bool pairs);
  static bool TextOutput(const State &state);
  static std::string ResultAssignment(const std::vector<std::string> &outputs);
  void OutputValues(const State &state, std::vector<std::string> *values,
                    std::vector<std::string> *types);
  void EmitYield(const std::vector<std::string> &values,
                 const std::vector<std::string> &types);
  void SetOutput(State &state, BufferBuilder output);
  BufferBuilder EmptyBuffer();
  void StartOutput(State &state);
  std::string OffsetAsI64(const std::string &offset);
  std::string BufferLength(const std::string &buffer);
  BufferBuilder BufferCall(const std::string &name,
                           const std::vector<std::string> &arguments,
                           const std::vector<std::string> &types);
  BufferBuilder AppendBuffer(const BufferBuilder &output,
                             const std::string &piece);
  std::string FinishBuffer(const BufferBuilder &output);
  void FlushOutput(State &state);
  void AppendOutput(State &state, const std::string &piece);
  std::string Compare(const std::string &predicate, const std::string &a,
                      const std::string &b);
  std::string Not(const std::string &condition);
  Value Get(Value subject, const std::string &key, bool used = true);
  static Value TupleResult(Value result, const Value &source);
  void Require(const std::string &condition, const std::string &diagnostic);
  static bool Reserved(const std::string &name);
  void GatherModule(const std::vector<Node> &nodes);
  void Calls(const Expr &expr, std::set<std::string> *calls);
  void ReferencedNames(const Expr &expr, std::set<std::string> *names);
  static bool ClosedRootExpression(const Expr &expr, const std::string &root,
                                   bool constructed);
  static bool LoopBindsRoot(const Node &node, const std::string &root);
  static bool ClosedRootNodes(const std::vector<Node> &nodes,
                              const std::string &root, const Node *constructor,
                              bool *constructed);
  static void LocalConstructors(
      const std::vector<Node> &nodes,
      std::map<std::string, std::vector<const Node *>> *constructors);
  static std::set<std::string> ClosedLocalRoots(const Node &macro);
  bool AnalyzeBindings(const Template &, const MacroAnalysis *);
  void SummarizeMacroObservations();
  bool RegionCallsSafe(const Expr &expr, const std::string &root);
  bool RegionCallsSafe(const std::vector<Node> &nodes, const std::string &root);
  struct ClosedRegion {
    const Node *owner;
    const Node *constructor;
    bool yes;
  };
  static void RegionCandidates(
      const std::vector<Node> &nodes,
      std::map<std::string, std::vector<ClosedRegion>> *candidates);
  bool ClosedRegionFrame(const std::vector<Node> &nodes,
                         const std::string &root,
                         const std::vector<ClosedRegion> &regions,
                         bool *crossed);
  void DiscoverClosedRegions(const std::vector<Node> &nodes,
                             const std::vector<std::string> &parameters = {});
  void ReferencedNames(const std::vector<Node> &nodes,
                       std::set<std::string> *names,
                       std::set<std::string> *writes,
                       std::set<size_t> *local_namespaces,
                       const std::set<std::string> &excluded = {},
                       bool region_exclusions = true);
  void AnalyzeCaptures(const std::string &name);
  void CloseCaptures();
  static State NamespaceSubset(const State &state, const std::set<size_t> &ids);
  static bool Constructor(const Node &node);
  size_t NamespaceId(const Node &node) const;
  void GatherNamespaces(const std::vector<Node> &nodes);
  void Prebind(const std::vector<Node> &nodes, State &state);
  void ResetLoopNamespaces(const std::vector<Node> &nodes, State &state);
  void NamespaceValues(const State &state, std::vector<std::string> *values,
                       std::vector<std::string> *types);
  State NamespaceResults(const State &state, std::vector<std::string> *values,
                         std::vector<std::string> *types);
  static std::set<size_t> ChangedNamespaces(const State &incoming,
                                            const State &yes, const State &no);
  void MergeNamespaces(State &state, State result, const State &yes,
                       const State &no);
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
                       State &state);
  Value Name(const std::string &name, State &state, size_t offset,
             bool used = true);

  Value Choice(const std::string &condition, const Expr &yes, const Expr &no,
               State &state);

  std::string Condition(const Expr &expr, State &state);

  Value Expression(const Expr &expr, State &state);

  Value LoopRow(const Loop &loop, const std::string &ordinal);

  Value LoopAttribute(const Expr &expr, State &);

  Value Test(const Expr &expr, State &state);

  Value Filter(const Expr &expr, State &state);

  Value Replace(const Value &subject, const std::vector<Value> &arguments,
                bool method);

  std::string MacroIdentity() const;

  std::string MacroSymbol(const std::string &name);
  bool InlineEffectfulMacro(const std::string &name) const;
  Value MacroCall(const Expr &expr, State &state);
  void EmitMacro(const Node &macro);
  GeneratedMacroFragment EmitMacroFragment();
  Value Function(const Expr &expr, State &state);

  static bool AppendIntegerJson(std::string_view text, bool negate,
                                std::string &json);
  bool AppendLiteralJson(const Expr &expr, std::string &json, bool &tuple_data);

  Value Collection(const Expr &expr, State &state);

  static void Assigned(const std::vector<Node> &nodes,
                       std::set<std::string> *names);

  void EmitIf(const Node &node, State &state);

  void EmitIf(const Node &node, const std::vector<Node> &otherwise,
              const std::string &condition, State &state);

  void Yield(State &state, const std::set<std::string> &names,
             const std::vector<std::string> &types,
             const std::set<size_t> &changed);

  void EmitLoop(const Node &node, State &state);

  bool PairOutput(const State &state) const;

  void EmitNodes(const std::vector<Node> &nodes, State &state);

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
  bool failed_ = false;
  bool uses_casing_ = false;
  bool uses_collections_ = false;
  size_t next_ = 0;
  unsigned indent_ = 0;
  struct FunctionFrame {
    Value environment;
    std::map<std::string, Value> workers;
    std::vector<Loop> loops;
    std::optional<std::string> macro;
  } frame_;
  std::map<std::string, std::string> literals_;
  std::map<std::string, std::string> declarations_;
  std::map<const Node *, size_t> namespace_ids_;
  std::vector<const Node *> namespace_nodes_;
  std::map<size_t, std::set<std::string>> namespace_fields_;
  std::map<std::string, const Node *> macros_;
  std::map<std::string, std::set<std::string>> macro_calls_;
  MacroRootObservations macro_observations_;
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
  bool canonical_macros_ = false;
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

} // namespace hrx::jinja::internal

#endif // HRX_SOLUTIONS_LIB_JINJA_LOWERING_CONTEXT_H_
