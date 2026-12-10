// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/encoding.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>

namespace hrx::jinja::internal {

void PublishModule(LoomModuleBuilder module, GeneratedTemplate &generated) {
  generated.source = module.Source();
  generated.literals.clear();
  generated.macro_fragments.clear();
  for (const auto &literal : module.Literals())
    generated.literals.push_back(
        {literal.symbol.name, literal.bytes,
         LoomModuleBuilder::LiteralDeclaration(literal)});
  for (const auto &macro : module.MacroGroups())
    generated.macro_fragments.push_back({macro.prefix, macro.capture_identity,
                                         macro.canonical_body, macro.symbols});
  generated.module =
      std::make_shared<const LoomModuleBuilder>(std::move(module));
}

bool Lowering::Run(const Template &ast, GeneratedTemplate *out,
                   const MacroAnalysis *source_macros) {
  State state;
  if (!ValidateInputs() || !AnalyzeBindings(ast, source_macros))
    return false;
  const std::string entrypoint = EntryPoint();
  FunctionBuilder function({entrypoint}, "public");
  function_ = &function;
  body_ = &function.Body();
  const auto environment = function.AddArgument("environment", "buffer");
  function.SetResults(selector_ ? std::vector<LoomText>{"i64", "i64"}
                                : std::vector<LoomText>{"buffer"});
  BeginFunctionOperands();
  frame_.environment = {environment, Tag(ValueTag::Mapping),
                        KnownKind::Mapping};
  // Environment bindings use an explicit JSON object.
  module_.Declare({"members"},
                  {{"buffer"}, {"buffer", "i32", "i64"}, {"value"}, "json"});
  const auto records = Fresh(), type = Fresh(), count = Fresh();
  Line(records + ", " + type + ", " + count + " = func.call " +
       SymbolRef{"members"} + "(" + environment +
       ") : (buffer) -> (buffer, i32, i64)");
  const auto object = Fresh(), is_object = Fresh();
  Line(object + " = scalar.constant " +
       std::to_string(static_cast<int32_t>(ValueTag::Mapping)) + " : i32");
  Line(is_object + " = scalar.cmpi eq, " + type + ", " + object + " : i32");
  Require(is_object, Literal("template environment must be a JSON object"));
  frame_.environment.parsed_members = records;
  frame_.environment.parsed_count = count;
  if (inputs_)
    BindInputs(function);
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
  module_.Define(std::move(function));
  if (!macros_.empty())
    EmitMacroFragment();
  if (!module_.Error().empty())
    Fail(0, module_.Error());
  if (failed_)
    return false;
  GeneratedTemplate result;
  PublishModule(std::move(module_), result);
  result.entrypoint = entrypoint;
  if (inputs_) {
    if (inputs_->record)
      result.native_input_bindings.push_back(inputs_->record->name);
    for (const auto &input : inputs_->values)
      result.native_input_bindings.push_back(input.name);
  }
  result.helper_requirements = {"lib/text/common/strings.loom",
                                "lib/text/common/json.loom",
                                "lib/text/common/jinja.loom"};
  if (uses_arithmetic_) {
    result.helper_requirements.push_back("lib/text/common/jinja_float.loom");
    result.helper_requirements.push_back("lib/text/common/jinja_numeric.loom");
  }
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
      ValueId bit;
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
  const SymbolRef symbol{SymbolPrefix() + "decisions"};
  module_.DefineOpaque(symbol, "global.rodata.def " + symbol +
                                   " = align(8) bytes(\"" + HexBytes(bytes) +
                                   "\")\n");
  const auto selections = decisions_->selections.size();
  const auto view_type = "view<" + std::to_string(selections) + "xi64>";
  const auto table = Fresh(), view = Fresh(), zero = Fresh();
  Line(table + " = global.load " + symbol + " : buffer");
  Line(zero + " = index.constant 0 : offset");
  Line(view + " = buffer.view " + table + "[" + zero + "] : buffer -> " +
       view_type);
  const auto index = Fresh(), bounded = Fresh(), selected = Fresh();
  Line(index + " = index.cast " + bits + " : i64 to index");
  // One i1 per predicate proves the table's exact finite index domain.
  Line(bounded + " = index.assume " + index + " [range(" + index + ", 0, " +
       std::to_string(selections - 1) + ")] : index");
  Line(selected + " = view.load " + view + "[" + bounded + "] : " + view_type +
       " -> i64");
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
  if (FindInput(name) && !frame_.workers.count(name)) {
    Fail(offset, "missing capture for named input: " + name);
    return Undefined();
  }
  auto value = frame_.workers.count(name)
                   ? frame_.workers.at(name)
                   : Get(frame_.environment, Literal(name));
  external_values_[value.data.empty() ? value.native_integer : value.data] =
      name;
  if (!value.data.empty())
    json_input_values_.insert(value.data);
  if (used)
    RecordExternal(name);
  return value;
}

bool Lowering::ValidateInputs() {
  if (!inputs_)
    return true;
  std::set<std::string> parameters{"environment"}, names;
  auto valid_name = [](const std::string &name) {
    const auto reserved =
        name.size() > 1 && name.front() == 'j' &&
        name.find_first_not_of("0123456789", 1) == std::string::npos;
    return !name.empty() && !reserved &&
           name.find_first_not_of(
               "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") ==
               std::string::npos;
  };
  for (const auto &parameter : inputs_->parameters)
    if (!valid_name(parameter.name) ||
        !parameters.insert(parameter.name).second)
      Fail(0, "native input parameters need distinct identifier names");
  auto is = [&](size_t index, InputParameterType type) {
    return index < inputs_->parameters.size() &&
           inputs_->parameters[index].type == type;
  };
  std::set<size_t> bound_parameters;
  for (const auto &input : inputs_->values) {
    const auto type = input.kind == InputValueKind::Integer
                          ? InputParameterType::Integer
                          : InputParameterType::Buffer;
    if (input.name.empty() || !names.insert(input.name).second ||
        !bound_parameters.insert(input.parameter).second ||
        !is(input.parameter, type) ||
        (input.present && !is(*input.present, InputParameterType::Predicate)))
      Fail(0, "invalid named input binding: " + input.name);
  }
  if (inputs_->record) {
    const auto &record = *inputs_->record;
    if (record.name.empty() || !names.insert(record.name).second ||
        product_ != LoweringProduct::Recipe)
      Fail(0, "invalid projected record binding: " + record.name);
    std::set<std::string> fields;
    for (const auto &field : record.fields) {
      if (field.name.empty() || !fields.insert(field.name).second ||
          !is(field.parameter, InputParameterType::Buffer) ||
          (field.kind == ProjectedFieldKind::NullableString) !=
              field.null_when_nonempty.has_value() ||
          (field.null_when_nonempty &&
           !is(*field.null_when_nonempty, InputParameterType::Buffer)))
        Fail(0, "invalid projected field binding: " + field.name);
    }
  }
  return !failed_;
}

const NamedInput *Lowering::FindInput(const std::string &name) const {
  if (!inputs_)
    return nullptr;
  const auto &values = inputs_->values;
  const auto found =
      std::find_if(values.begin(), values.end(),
                   [&](const auto &input) { return name == input.name; });
  return found == values.end() ? nullptr : &*found;
}

void Lowering::BindInput(const NamedInput &input, ValueId value,
                         ValueId present) {
  const bool integer = input.kind == InputValueKind::Integer;
  const bool mapping = input.kind == InputValueKind::Mapping;
  const auto tag = integer   ? ValueTag::Number
                   : mapping ? ValueTag::Mapping
                             : ValueTag::String;
  Value bound;
  if (present.empty()) {
    bound = integer ? Integer(value)
                    : Value{value, Tag(tag),
                            mapping ? KnownKind::Mapping : KnownKind::String};
  } else {
    const auto kind = Fresh();
    Line(kind + " = scf.select " + present + ", " + Tag(tag) + ", " +
         Tag(ValueTag::Undefined) + " : i64");
    if (integer) {
      bound = {ValueId{}, kind};
      bound.native_integer = value;
      bound.native_integer_present = present;
    } else {
      const auto data = Fresh();
      Line(data + " = scf.select " + present + ", " + value + ", " +
           Literal("") + " : buffer");
      bound = {data, kind};
    }
  }
  frame_.workers[input.name] = std::move(bound);
}

void Lowering::BindInputs(FunctionBuilder &function) {
  std::vector<ValueId> parameters;
  for (const auto &parameter : inputs_->parameters) {
    const char *type = parameter.type == InputParameterType::Buffer ? "buffer"
                       : parameter.type == InputParameterType::Integer ? "i64"
                                                                       : "i1";
    parameters.push_back(function.AddArgument(parameter.name, type));
  }
  for (const auto &input : inputs_->values)
    BindInput(input, parameters[input.parameter],
              input.present ? parameters[*input.present] : ValueId{});
  if (!inputs_->record)
    return;
  std::map<size_t, ValueId> nonempty;
  auto present = [&](size_t index) {
    const auto [position, inserted] = nonempty.try_emplace(index);
    if (inserted)
      position->second = BufferPresent(parameters[index]);
    return position->second;
  };
  for (const auto &field : inputs_->record->fields) {
    const auto buffer = parameters[field.parameter];
    if (field.kind == ProjectedFieldKind::String) {
      projected_fields_[field.name] = {buffer, Tag(ValueTag::String),
                                       KnownKind::String};
    } else if (field.kind == ProjectedFieldKind::OptionalString) {
      const auto kind = Fresh();
      Line(kind + " = scf.select " + present(field.parameter) + ", " +
           Tag(ValueTag::String) + ", " + Tag(ValueTag::Undefined) + " : i64");
      projected_fields_[field.name] = {buffer, kind};
    } else {
      const auto empty = Not(present(field.parameter));
      const auto control = present(*field.null_when_nonempty);
      const auto is_null = Fresh(), kind = Fresh(), data = Fresh();
      Line(is_null + " = scalar.andi " + empty + ", " + control + " : i1");
      Line(kind + " = scf.select " + is_null + ", " + Tag(ValueTag::None) +
           ", " + Tag(ValueTag::String) + " : i64");
      Line(data + " = scf.select " + is_null + ", " + Literal("") + ", " +
           buffer + " : buffer");
      projected_fields_[field.name] = {data, kind};
    }
  }
}

ValueId Lowering::BufferPresent(ValueId buffer) {
  const auto length = Fresh(), zero = Fresh(), present = Fresh();
  Line(length + " = buffer.length " + buffer);
  Line(zero + " = index.constant 0 : offset");
  Line(present + " = index.cmp ne, " + length + ", " + zero + " : offset");
  return present;
}

Value Lowering::ProjectedValue(const std::string &field) {
  const auto found = projected_fields_.find(field);
  return found == projected_fields_.end() ? Undefined() : found->second;
}

bool Lowering::ProjectedRoot(const Expr &expr) const {
  return inputs_ && inputs_->record && !frame_.macro &&
         expr.kind == Expr::Kind::Name && expr.text == inputs_->record->name;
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

ValueId Lowering::Fresh() { return function_->NewValue(); }

void Lowering::Line(LoomText line) { body_->Emit(std::move(line)); }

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
  external_values_.clear();
  json_input_values_.clear();
  nested_lookups_.clear();
  member_tables_.clear();
  integer_boxes_.clear();
  function_operands_ = {};
}

void Lowering::OperandLine(LoomText line) {
  // A statically discarded arm may need fresh operands during validation.
  // Keep their definitions in that arm rather than the live prelude.
  auto &owner = validation_literals_ ? *body_ : function_->Prelude();
  owner.Emit(std::move(line));
}

ValueId Lowering::I64(int64_t value) {
  auto &operands = function_operands_.integers;
  const auto found = operands.find(value);
  if (found != operands.end())
    return found->second;
  const auto name = Fresh();
  OperandLine(name + " = scalar.constant " + std::to_string(value) + " : i64");
  operands.emplace(value, name);
  function_operands_.integer_constants.emplace(name, value);
  return name;
}

ValueId Lowering::Bool(bool value) {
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

std::optional<bool> Lowering::ConstantBool(ValueId value) const {
  for (const auto &[truth, operand] : function_operands_.booleans)
    if (operand == value)
      return truth;
  return std::nullopt;
}

std::optional<int64_t> Lowering::ConstantInteger(ValueId value) const {
  const auto found = function_operands_.integer_constants.find(value);
  if (found == function_operands_.integer_constants.end())
    return std::nullopt;
  return found->second;
}

std::optional<int64_t> Lowering::ConstantIntegral(const Value &value) const {
  if (const auto boolean = ConstantBool(value.native_predicate))
    return *boolean ? 1 : 0;
  if (!value.native_integer_present.empty())
    return std::nullopt;
  return ConstantInteger(value.native_integer);
}

std::optional<double>
Lowering::ConstantFloatingOperand(const Value &value) const {
  // The runtime checks this bound before any mixed numeric operation.
  constexpr int64_t exact_limit = 1LL << 53;
  if (const auto integer = ConstantIntegral(value)) {
    if (*integer >= -exact_limit && *integer <= exact_limit)
      return static_cast<double>(*integer);
    return std::nullopt;
  }
  if (value.known == KnownKind::Floating)
    if (const auto text = ConstantText(value.data)) {
      double number = 0;
      const auto parsed =
          std::from_chars(text->data(), text->data() + text->size(), number);
      if (parsed.ec == std::errc{} &&
          parsed.ptr == text->data() + text->size() && std::isfinite(number))
        return number;
    }
  return std::nullopt;
}

std::optional<std::string_view> Lowering::ConstantText(ValueId value) const {
  const auto found = function_operands_.literal_text.find(value);
  if (found == function_operands_.literal_text.end())
    return std::nullopt;
  return found->second;
}

ValueId Lowering::Literal(std::string_view bytes) {
  auto &owner = validation_literals_ ? *validation_literals_
                : canonical_macros_  ? macro_module_
                                     : module_;
  const auto role = validation_literals_ ? "validation_literal."
                    : frame_.macro       ? "macro_literal."
                                         : "literal.";
  const auto symbol = owner.InternLiteral(
      bytes, SymbolPrefix() + role + std::to_string(owner.Literals().size()));
  auto &operands = function_operands_.literals;
  const auto loaded = operands.find(symbol.name);
  if (loaded != operands.end())
    return loaded->second;
  const auto value = Fresh();
  OperandLine(value + " = global.load " + symbol + " : buffer");
  operands.emplace(symbol.name, value);
  function_operands_.literal_text.emplace(value, owner.LiteralBytes(symbol));
  return value;
}

Value Lowering::Undefined() {
  return {Literal(""), Tag(ValueTag::Undefined), KnownKind::Undefined};
}

Value Lowering::String(std::string_view text) {
  return {Literal(text), Tag(ValueTag::String), KnownKind::String};
}

Value Lowering::Boolean(ValueId condition) {
  if (const auto truth = ConstantBool(condition))
    return {Literal(""),
            Tag(*truth ? ValueTag::True : ValueTag::False),
            KnownKind::Boolean,
            false,
            {},
            condition};
  const auto yes = Tag(ValueTag::True), no = Tag(ValueTag::False),
             kind = Fresh();
  Line(kind + " = scf.select " + condition + ", " + yes + ", " + no + " : i64");
  return {Literal(""), kind, KnownKind::Boolean, false, {}, condition};
}

Value Lowering::Integer(ValueId scalar) {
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
          known == KnownKind::Integer ? I64(scalar) : ValueId{}};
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

ValueId Lowering::Call(const std::string &name,
                       const std::vector<ValueId> &arguments,
                       const std::vector<std::string> &types,
                       const std::string &result_type,
                       const std::vector<std::string> &argument_names) {
  if (!dormant_branch_)
    module_.Declare({name}, {types, {result_type}, argument_names});
  const auto value = Fresh();
  Line(value + " = func.call " + SymbolRef{name} + "(" + Join(arguments) +
       ") : (" + Join(types) + ") -> (" + result_type + ")");
  return value;
}

ValueId Lowering::TextEqual(ValueId left, ValueId right) {
  const auto a = ConstantText(left), b = ConstantText(right);
  if (a && b)
    return Bool(*a == *b);
  // Match the declaration shared with generated Serve controls.
  return Call("text.equal", {left, right}, {"buffer", "buffer"}, "i1",
              {"a", "b"});
}

Value Lowering::Pair(const std::string &name,
                     const std::vector<ValueId> &arguments,
                     const std::vector<std::string> &types) {
  Declare(name, types, {"buffer", "i64"});
  Value result{Fresh(), Fresh()};
  Line(result.data + ", " + result.kind + " = func.call " + SymbolRef{name} +
       "(" + Join(arguments) + ") : (" + Join(types) + ") -> (buffer, i64)");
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
    value.kind = Tag(ValueTag::List);
    break;
  case KnownKind::PackedList:
    value.kind = Tag(ValueTag::PackedList);
    break;
  case KnownKind::Tuple:
    value.kind = Tag(ValueTag::PackedTuple);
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

LoomText Lowering::Join(const std::vector<ValueId> &values) {
  LoomText result;
  for (const auto value : values) {
    if (!result.empty())
      result += ", ";
    result += value;
  }
  return result;
}

std::vector<ValueBinding>
Lowering::Bindings(const std::vector<ValueId> &values,
                   const std::vector<std::string> &types) {
  std::vector<ValueBinding> result;
  result.reserve(values.size());
  for (size_t i = 0; i < values.size(); ++i)
    result.push_back({values[i], types.at(i)});
  return result;
}

void Lowering::Declare(const std::string &name,
                       const std::vector<std::string> &types,
                       const std::vector<std::string> &results) {
  if (!dormant_branch_)
    module_.Declare({name}, {types, results});
}

// Reuse materialization only when its SSA definition dominates this use.
ValueId Lowering::Data(const Value &value) {
  if (!value.data.empty())
    return value.data;
  const auto identity =
      std::make_pair(value.native_integer, value.native_integer_present);
  if (const auto found = integer_boxes_.find(identity);
      found != integer_boxes_.end())
    return found->second;
  if (value.native_integer_present.empty()) {
    const auto text =
        Call("jinja.integer", {value.native_integer}, {"i64"}, "buffer");
    integer_boxes_.emplace(identity, text);
    return text;
  }
  const auto result = Fresh();
  auto yes = CaptureBranch([&] {
    const auto text =
        Call("jinja.integer", {value.native_integer}, {"i64"}, "buffer");
    EmitYield({text}, {"buffer"});
  });
  LoomBlock no;
  no.Emit("scf.yield " + Literal("") + " : buffer");
  body_->Emit(IfRegion{value.native_integer_present,
                       {{result, "buffer"}},
                       std::move(yes),
                       std::move(no)});
  integer_boxes_.emplace(identity, result);
  return result;
}

std::optional<bool> Lowering::ConstantTruth(const Value &value) const {
  if (value.known == KnownKind::None || value.known == KnownKind::Undefined ||
      value.known == KnownKind::Callable)
    return false;
  if (const auto integer = ConstantIntegral(value))
    return *integer != 0;
  if (value.known == KnownKind::String)
    if (const auto text = ConstantText(value.data))
      return !text->empty();
  if (value.known == KnownKind::Floating)
    if (const auto number = ConstantFloatingOperand(value))
      return *number != 0.0;
  return std::nullopt;
}

ValueId Lowering::Truth(Value value) {
  if (const auto truth = ConstantTruth(value))
    return Bool(*truth);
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
  if (value.known == KnownKind::String)
    return Compare("ne", BufferLength(value.data), I64(0));
  return Call("jinja.truth", {Data(value), value.kind}, {"buffer", "i64"},
              "i1");
}

ValueId Lowering::ToString(Value value) {
  if (value.known == KnownKind::String)
    return value.data;
  if (value.known == KnownKind::None)
    return Literal("None");
  if (value.known == KnownKind::Undefined)
    return Literal("");
  if (const auto boolean = ConstantBool(value.native_predicate))
    return Literal(*boolean ? "True" : "False");
  if (const auto integer = ConstantIntegral(value))
    return Literal(std::to_string(*integer));
  // A selector can buffer template text while computing a native pair.
  // Preserve the checked conversion of ordinary JSON in those buffers.
  const bool strict = selector_ && (value.known == KnownKind::List ||
                                    value.known == KnownKind::Mapping ||
                                    json_input_values_.count(value.data));
  return Call(strict ? "jinja.string" : "jinja.display",
              {Data(value), value.kind}, {"buffer", "i64"}, "buffer");
}

ValueId Lowering::ToInteger(Value value) {
  if (const auto integer = ConstantIntegral(value))
    return I64(*integer);
  if (!value.native_integer.empty()) {
    if (!value.native_integer_present.empty())
      Require(value.native_integer_present,
              Literal("cannot convert Undefined to integer"));
    return value.native_integer;
  }
  return Call("jinja.tointeger", {Data(value), value.kind}, {"buffer", "i64"},
              "i64");
}

ValueId Lowering::Concat(ValueId left, ValueId right) {
  const auto a = ConstantText(left), b = ConstantText(right);
  if (a && b)
    return Literal(std::string(*a) + std::string(*b));
  return Call("jinja.join", {left, right}, {"buffer", "buffer"}, "buffer");
}

ValueId Lowering::Compare(const std::string &predicate, ValueId a, ValueId b) {
  const auto left = ConstantInteger(a), right = ConstantInteger(b);
  if (left && right) {
    if (predicate == "eq")
      return Bool(*left == *right);
    if (predicate == "ne")
      return Bool(*left != *right);
    if (predicate == "slt")
      return Bool(*left < *right);
    if (predicate == "sle")
      return Bool(*left <= *right);
    if (predicate == "sgt")
      return Bool(*left > *right);
    if (predicate == "sge")
      return Bool(*left >= *right);
  }
  const auto result = Fresh();
  Line(result + " = scalar.cmpi " + predicate + ", " + a + ", " + b + " : i64");
  return result;
}

ValueId Lowering::Not(ValueId condition) {
  if (const auto truth = ConstantBool(condition))
    return Bool(!*truth);
  const auto no = Bool(false), result = Fresh();
  Line(result + " = scalar.cmpi eq, " + condition + ", " + no + " : i1");
  return result;
}

ValueId Lowering::Or(ValueId left, ValueId right) {
  if (const auto truth = ConstantBool(left))
    return *truth ? left : right;
  if (const auto truth = ConstantBool(right))
    return *truth ? right : left;
  const auto result = Fresh();
  Line(result + " = scalar.ori " + left + ", " + right + " : i1");
  return result;
}

void Lowering::Require(ValueId condition, ValueId diagnostic) {
  module_.Declare(
      {"require"},
      {{"i32", "buffer"}, {}, {"condition", "diagnostic"}, "input", false});
  auto &operands = function_operands_;
  if (operands.require_true.empty()) {
    operands.require_true = Fresh();
    operands.require_false = Fresh();
    OperandLine(operands.require_true + " = scalar.constant 1 : i32");
    OperandLine(operands.require_false + " = scalar.constant 0 : i32");
  }
  const auto condition32 = Fresh();
  Line(condition32 + " = scf.select " + condition + ", " +
       operands.require_true + ", " + operands.require_false + " : i32");
  Line("func.call " + SymbolRef{"require"} + "(" + condition32 + ", " +
       diagnostic + ") : (i32, buffer)");
}

} // namespace hrx::jinja::internal
