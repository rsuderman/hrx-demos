// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/emission.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>

namespace hrx::jinja::internal {

std::string FragmentSource(const GeneratedMacroFragment &fragment) {
  std::map<std::string, std::string> names;
  for (const auto &symbol : fragment.symbols)
    names.emplace(std::string(kMacroPrefix) + symbol, fragment.prefix + symbol);
  return internal::RewriteSymbols(fragment.source, names, '@');
}

bool Lowering::Run(const Template &ast, GeneratedTemplate *out,
                   const MacroAnalysis *source_macros) {
  State state;
  if (worker_bindings_) {
    std::set<std::string> unique;
    for (const auto &name : worker_bindings_->names)
      if (name.empty() || !unique.insert(name).second) {
        Fail(0, "adaptation worker bindings must be distinct nonempty names");
        return false;
      }
  }
  if (!AnalyzeBindings(ast, source_macros))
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
  frame_.environment = {"%environment", Tag(ValueTag::Mapping),
                        KnownKind::Mapping};
  // The explicit environment ABI is a JSON object, not an arbitrary JSON
  // scalar/container whose missing fields would accidentally look Undefined.
  declarations_["members"] =
      "func.decl import(\"json\") @members(%value: buffer) -> (buffer, i32, i64)";
  const auto records = Fresh(), type = Fresh(), count = Fresh();
  Line(records + ", " + type + ", " + count +
       " = func.call @members(%environment) : (buffer) -> (buffer, i32, i64)");
  const auto object = Fresh(), is_object = Fresh();
  Line(object + " = scalar.constant " +
       std::to_string(static_cast<int32_t>(ValueTag::Mapping)) + " : i32");
  Line(is_object + " = scalar.cmpi eq, " + type + ", " + object + " : i32");
  Require(is_object, Literal("template environment must be a JSON object"));
  frame_.environment.parsed_members = records;
  frame_.environment.parsed_count = count;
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
    Line(content_kind + " = scf.select " + null_content + ", " +
         Tag(ValueTag::None) + ", " + Tag(ValueTag::String) + " : i64");
    const auto content_data = Fresh();
    Line(content_data + " = scf.select " + null_content + ", " + Literal("") +
         ", %content : buffer");
    completion_fields_["content"] = {content_data, content_kind};
    BindCompletionOptional("reasoning_content", "%reasoning",
                           BufferPresent("%reasoning"));
    BindCompletionOptional("tool_calls", "%formatted_tools", has_tools);
    frame_.workers[completion_bindings_->formatted_tools_name] = {
        "%formatted_tools", Tag(ValueTag::String), KnownKind::String};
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
  if (!macros_.empty())
    result.macro_fragments.push_back(EmitMacroFragment());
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

void Lowering::EmitCompactDecision(State &state) {
  auto bits = I64(0);
  {
    ScopedValue facts(decision_facts_);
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
  }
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

void Lowering::RecordExternal(const std::string &name) {
  if (frame_.macro)
    macro_external_bindings_[*frame_.macro].insert(name);
  else
    external_bindings_.insert(name);
}

void Lowering::RecordProtected(const std::string &name) {
  if (frame_.macro)
    macro_protected_bindings_[*frame_.macro].insert(name);
  else
    protected_bindings_.insert(name);
}

void Lowering::UseExternal(const Value &value) {
  const auto found = external_values_.find(
      value.data.empty() ? value.native_integer : value.data);
  if (found != external_values_.end())
    RecordExternal(found->second);
}

Value Lowering::External(const std::string &name, bool used, size_t offset) {
  if (WorkerIndex(name) != 4 && !frame_.workers.count(name)) {
    Fail(offset, "missing adaptation worker capture: " + name);
    return Undefined();
  }
  auto value = frame_.workers.count(name)
                   ? frame_.workers.at(name)
                   : Get(frame_.environment, Literal(name));
  external_values_[value.data.empty() ? value.native_integer : value.data] =
      name;
  if (used)
    RecordExternal(name);
  return value;
}

size_t Lowering::WorkerIndex(const std::string &name) const {
  if (!worker_bindings_)
    return 4;
  const auto &names = worker_bindings_->names;
  return std::find(names.begin(), names.end(), name) - names.begin();
}

void Lowering::BindWorker(size_t role, const std::string &value,
                          const std::string &present) {
  Value bound;
  if (role == 0)
    bound = {value, Tag(ValueTag::Mapping), KnownKind::Mapping};
  else if (role == 1)
    bound = Integer(value);
  else {
    const auto yes = Tag(role == 2 ? ValueTag::Mapping : ValueTag::Number),
               no = Tag(ValueTag::Undefined), kind = Fresh();
    Line(kind + " = scf.select " + present + ", " + yes + ", " + no + " : i64");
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
  frame_.workers[worker_bindings_->names[role]] = std::move(bound);
}

std::string Lowering::BufferPresent(const std::string &buffer) {
  const auto length = Fresh(), zero = Fresh(), present = Fresh();
  Line(length + " = buffer.length " + buffer);
  Line(zero + " = index.constant 0 : offset");
  Line(present + " = index.cmp ne, " + length + ", " + zero + " : offset");
  return present;
}

void Lowering::BindCompletionOptional(const std::string &field,
                                      const std::string &buffer,
                                      const std::string &present) {
  const auto kind = Fresh();
  Line(kind + " = scf.select " + present + ", " + Tag(ValueTag::String) + ", " +
       Tag(ValueTag::Undefined) + " : i64");
  completion_fields_[field] = {buffer, kind};
}

Value Lowering::CompletionField(const std::string &field) {
  const auto found = completion_fields_.find(field);
  return found == completion_fields_.end() ? Undefined() : found->second;
}

bool Lowering::CompletionRoot(const Expr &e) const {
  return completion_bindings_ && !frame_.macro && e.kind == Expr::Kind::Name &&
         e.text == completion_bindings_->assistant_name;
}

std::string Lowering::EntryPoint() const {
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

std::string Lowering::SymbolPrefix() const {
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

std::string Lowering::Fresh() { return "%j" + std::to_string(next_++); }

void Lowering::Line(const std::string &line) {
  body_ << std::string(indent_ * 2, ' ') << line << '\n';
}

void Lowering::Fail(size_t offset, const std::string &message) {
  if (!failed_ && diagnostic_) {
    diagnostic_->offset = std::min(offset, source_.size());
    diagnostic_->message = message;
  }
  failed_ = true;
}

// Pure operands are owned by one actual function, including each macro.
// Captured regions keep this frame so its entry prelude dominates every use.

void Lowering::BeginFunctionOperands() {
  nested_lookups_.clear();
  function_operands_ = {};
  function_operands_.insertion = static_cast<size_t>(body_.tellp());
  function_operands_.indent = indent_;
}

void Lowering::FinishFunctionOperands() {
  auto source = body_.str();
  source.insert(function_operands_.insertion, function_operands_.prelude);
  body_.str(source);
  body_.seekp(0, std::ios_base::end);
  function_operands_ = {};
}

void Lowering::OperandLine(const std::string &line) {
  function_operands_.prelude +=
      std::string(function_operands_.indent * 2, ' ') + line + "\n";
}

std::string Lowering::I64(int64_t value) {
  auto &operands = function_operands_.integers;
  const auto found = operands.find(value);
  if (found != operands.end())
    return found->second;
  const auto name = Fresh();
  OperandLine(name + " = scalar.constant " + std::to_string(value) + " : i64");
  operands.emplace(value, name);
  return name;
}

std::string Lowering::Bool(bool value) {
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

std::string Lowering::Literal(std::string_view bytes) {
  auto found = literals_.find(std::string(bytes));
  if (found == literals_.end()) {
    const auto name = std::string(SymbolPrefix()) +
                      (frame_.macro ? "macro_literal." : "literal.") +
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

Value Lowering::Undefined() {
  return {Literal(""), Tag(ValueTag::Undefined), KnownKind::Undefined};
}

Value Lowering::String(std::string_view text) {
  return {Literal(text), Tag(ValueTag::String), KnownKind::String};
}

Value Lowering::Boolean(std::string condition) {
  const auto yes = Tag(ValueTag::True), no = Tag(ValueTag::False),
             kind = Fresh();
  Line(kind + " = scf.select " + condition + ", " + yes + ", " + no + " : i64");
  return {Literal(""), kind, KnownKind::Boolean, false, {}, condition};
}

Value Lowering::Integer(const std::string &scalar) {
  return {{}, Tag(ValueTag::Number), KnownKind::Integer, false, scalar};
}

Value Lowering::IntegerLiteral(std::string_view text) {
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
  return {Literal(text), Tag(ValueTag::Number), known, false,
          known == KnownKind::Integer ? I64(scalar) : std::string{}};
}

std::string Lowering::FloatingSpelling(std::string_view text, size_t offset) {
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

Value Lowering::FloatingLiteral(std::string_view text, size_t offset) {
  const auto spelling = FloatingSpelling(text, offset);
  if (spelling.empty())
    return Undefined();
  return {Literal(spelling), Tag(ValueTag::Number), KnownKind::Floating};
}

std::string Lowering::Call(const std::string &name,
                           const std::vector<std::string> &arguments,
                           const std::vector<std::string> &types,
                           const std::string &result_type) {
  Declare(name, types, {result_type});
  const auto value = Fresh();
  Line(value + " = func.call @" + name + "(" + Join(arguments) + ") : (" +
       Join(types) + ") -> (" + result_type + ")");
  return value;
}

Value Lowering::Pair(const std::string &name,
                     const std::vector<std::string> &arguments,
                     const std::vector<std::string> &types) {
  Declare(name, types, {"buffer", "i64"});
  Value result{Fresh(), Fresh()};
  Line(result.data + ", " + result.kind + " = func.call @" + name + "(" +
       Join(arguments) + ") : (" + Join(types) + ") -> (buffer, i64)");
  return result;
}

void Lowering::SetKnownResultKind(Value &value, KnownKind known) {
  value.known = known;
  // Successful typed producers already establish these facts. Keep their
  // calls and validation, but expose the result tag without another helper
  // summary/branch propagation. Boolean has two tags; Unknown stays dynamic.
  switch (known) {
  case KnownKind::String:
    value.kind = Tag(ValueTag::String);
    break;
  case KnownKind::Integer:
    value.kind = Tag(ValueTag::Number);
    break;
  case KnownKind::List:
  case KnownKind::Tuple:
    value.kind = Tag(ValueTag::List);
    break;
  default:
    break;
  }
}

std::string Lowering::Join(const std::vector<std::string> &values) {
  std::string result;
  for (const auto &value : values) {
    if (!result.empty())
      result += ", ";
    result += value;
  }
  return result;
}

void Lowering::Declare(const std::string &name,
                       const std::vector<std::string> &types,
                       const std::vector<std::string> &results) {
  std::vector<std::string> arguments;
  for (size_t i = 0; i < types.size(); ++i)
    arguments.push_back("%a" + std::to_string(i) + ": " + types[i]);
  declarations_[name] = "func.decl @" + name + "(" + Join(arguments) +
                        ") -> (" + Join(results) + ")";
}

// Materialize at the consumer, never memoizing a region-local SSA name into
// a Value that may also be used by a sibling branch.

std::string Lowering::Data(const Value &value) {
  if (!value.data.empty())
    return value.data;
  if (value.native_integer_present.empty())
    return Call("jinja.integer", {value.native_integer}, {"i64"}, "buffer");
  const auto result = Fresh();
  Line(result + " = scf.if " + value.native_integer_present + " -> (buffer) {");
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

std::string Lowering::Truth(Value value) {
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
    return Compare("eq", value.kind, Tag(ValueTag::True));
  return Call("jinja.truth", {Data(value), value.kind}, {"buffer", "i64"},
              "i1");
}

std::string Lowering::ToString(Value value) {
  if (value.known == KnownKind::String)
    return value.data;
  return Call("jinja.string", {Data(value), value.kind}, {"buffer", "i64"},
              "buffer");
}

std::string Lowering::ToInteger(Value value) {
  if (!value.native_integer.empty()) {
    if (!value.native_integer_present.empty())
      Require(value.native_integer_present,
              Literal("cannot convert Undefined to integer"));
    return value.native_integer;
  }
  return Call("jinja.tointeger", {Data(value), value.kind}, {"buffer", "i64"},
              "i64");
}

std::string Lowering::Concat(const std::string &left,
                             const std::string &right) {
  return Call("jinja.join", {left, right}, {"buffer", "buffer"}, "buffer");
}

std::string Lowering::Compare(const std::string &predicate,
                              const std::string &a, const std::string &b) {
  const auto result = Fresh();
  Line(result + " = scalar.cmpi " + predicate + ", " + a + ", " + b + " : i64");
  return result;
}

std::string Lowering::Not(const std::string &condition) {
  const auto no = Bool(false), result = Fresh();
  Line(result + " = scalar.cmpi eq, " + condition + ", " + no + " : i1");
  return result;
}

void Lowering::Require(const std::string &condition,
                       const std::string &diagnostic) {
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

} // namespace hrx::jinja::internal
