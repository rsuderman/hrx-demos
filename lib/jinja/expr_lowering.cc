// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/encoding.h"
#include "lib/jinja/parser.h"
#include "lib/jinja/source_template.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iterator>
#include <limits>

namespace hrx::jinja::internal {

namespace {

std::optional<ValueTag> ExactTag(KnownKind kind) {
  switch (kind) {
  case KnownKind::String:
    return ValueTag::String;
  case KnownKind::Integer:
  case KnownKind::Floating:
    return ValueTag::Number;
  case KnownKind::Mapping:
    return ValueTag::Mapping;
  case KnownKind::List:
  case KnownKind::Tuple:
    return ValueTag::List;
  case KnownKind::None:
    return ValueTag::None;
  case KnownKind::Undefined:
    return ValueTag::Undefined;
  case KnownKind::Callable:
    return ValueTag::Callable;
  case KnownKind::Unknown:
  case KnownKind::Boolean:
    return std::nullopt;
  }
  return std::nullopt;
}

const std::map<std::string_view, std::pair<std::string_view, int64_t>>
    kOrderingPredicates{{"<", {"slt", 0}},
                        {"<=", {"sle", 1}},
                        {">", {"sgt", 2}},
                        {">=", {"sge", 3}}};

bool IsComparison(std::string_view op) {
  return op == "==" || op == "!=" || op == "in" || op == "not in" ||
         kOrderingPredicates.count(op) != 0;
}

bool ProvenScalar(KnownKind kind) {
  return kind != KnownKind::Unknown && kind != KnownKind::List &&
         kind != KnownKind::Tuple && kind != KnownKind::Mapping;
}

bool DisjointEqualityKinds(KnownKind a, KnownKind b) {
  const auto a_tag = ExactTag(a), b_tag = ExactTag(b);
  if (a_tag && b_tag)
    return *a_tag != *b_tag;
  if (b == KnownKind::Boolean)
    return a_tag && *a_tag != ValueTag::Number;
  return a == KnownKind::Boolean && b_tag && *b_tag != ValueTag::Number;
}

std::optional<int64_t> FoldIntegerBinary(std::string_view op, int64_t a,
                                         int64_t b) {
  int64_t result;
  if (op == "+" && !__builtin_add_overflow(a, b, &result))
    return result;
  if (op == "-" && !__builtin_sub_overflow(a, b, &result))
    return result;
  if (op == "%" && b != 0) {
    if (b == -1)
      return 0;
    result = a % b;
    if (result != 0 && (result < 0) != (b < 0))
      result += b;
    return result;
  }
  return std::nullopt;
}

// Jinja classifies digit-only components before converting them to int.
// Digit characters outside the decimal set are invalid in that conversion.
bool NonDecimalDigit(uint32_t value) {
  static constexpr std::pair<uint32_t, uint32_t> ranges[] = {
      {0xb2, 0xb3},       {0xb9, 0xb9},       {0x1369, 0x1371},
      {0x19da, 0x19da},   {0x2070, 0x2070},   {0x2074, 0x2079},
      {0x2080, 0x2089},   {0x2460, 0x2468},   {0x2474, 0x247c},
      {0x2488, 0x2490},   {0x24ea, 0x24ea},   {0x24f5, 0x24fd},
      {0x24ff, 0x24ff},   {0x2776, 0x277e},   {0x2780, 0x2788},
      {0x278a, 0x2792},   {0x10a40, 0x10a43}, {0x10e60, 0x10e68},
      {0x11052, 0x1105a}, {0x1f100, 0x1f10a}};
  return std::any_of(std::begin(ranges), std::end(ranges), [value](auto range) {
    return range.first <= value && value <= range.second;
  });
}

// Unicode 16 decimal zeroes from UnicodeData. Each starts a run of ten
// digits with consecutive decimal values.
std::optional<std::string> DecimalAttributePart(std::string_view part) {
  static constexpr uint32_t zeroes[] = {
      0x30,    0x660,   0x6f0,   0x7c0,   0x966,   0x9e6,   0xa66,   0xae6,
      0xb66,   0xbe6,   0xc66,   0xce6,   0xd66,   0xde6,   0xe50,   0xed0,
      0xf20,   0x1040,  0x1090,  0x17e0,  0x1810,  0x1946,  0x19d0,  0x1a80,
      0x1a90,  0x1b50,  0x1bb0,  0x1c40,  0x1c50,  0xa620,  0xa8d0,  0xa900,
      0xa9d0,  0xa9f0,  0xaa50,  0xabf0,  0xff10,  0x104a0, 0x10d30, 0x10d40,
      0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
      0x116c0, 0x116d0, 0x116da, 0x11730, 0x118e0, 0x11950, 0x11bf0, 0x11c50,
      0x11d50, 0x11da0, 0x11f50, 0x16130, 0x16a60, 0x16ac0, 0x16b50, 0x16d70,
      0x1ccf0, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0,
      0x1e4f0, 0x1e5f1, 0x1e950, 0x1fbf0,
  };
  if (part.empty())
    return std::nullopt;
  std::string digits;
  bool invalid_digit = false;
  for (size_t first = 0; first < part.size();) {
    uint32_t codepoint = 0;
    const auto width = Utf8CodePoint(part, first, &codepoint);
    if (!width)
      return std::nullopt;
    auto zero =
        std::upper_bound(std::begin(zeroes), std::end(zeroes), codepoint);
    first += width;
    if (zero != std::begin(zeroes)) {
      const auto digit = codepoint - *std::prev(zero);
      if (digit <= 9) {
        digits += static_cast<char>('0' + digit);
        continue;
      }
    }
    if (!NonDecimalDigit(codepoint))
      return std::nullopt;
    invalid_digit = true;
  }
  if (invalid_digit)
    return "null";
  const auto nonzero = digits.find_first_not_of('0');
  return nonzero == std::string::npos ? "0" : digits.substr(nonzero);
}

// A parsed attribute path contains JSON string or integer components. Sort
// additionally accepts multiple paths separated by commas.
std::string EncodeAttributePath(std::string_view path) {
  std::string json = "[";
  for (size_t first = 0;;) {
    const auto dot = path.find('.', first);
    const auto part =
        path.substr(first, dot == std::string_view::npos ? dot : dot - first);
    if (const auto decimal = DecimalAttributePart(part)) {
      if (*decimal == "null")
        return "null";
      json += *decimal;
    } else {
      json += QuoteJsonString(part, /*short_controls=*/true);
    }
    if (dot == std::string_view::npos)
      break;
    json += ',';
    first = dot + 1;
  }
  return json + ']';
}

std::optional<std::string> EncodeAttribute(const Expr &attribute,
                                           bool multiple) {
  using Kind = Expr::Kind;
  if (attribute.kind == Kind::None)
    return "[]";
  std::string json;
  if (attribute.kind == Kind::Integer) {
    json = '[' + attribute.text + ']';
  } else if (attribute.kind == Kind::Unary && attribute.args.size() == 1 &&
             attribute.args[0].kind == Kind::Integer &&
             (attribute.text == "-" || attribute.text == "+")) {
    json = std::string(attribute.text == "-" ? "[-" : "[") +
           attribute.args[0].text + ']';
  } else if (attribute.kind == Kind::String) {
    if (!multiple)
      return EncodeAttributePath(attribute.text);
    json = "[";
    for (size_t first = 0;;) {
      const auto comma = attribute.text.find(',', first);
      const auto path = EncodeAttributePath(
          std::string_view(attribute.text)
              .substr(first,
                      comma == std::string::npos ? comma : comma - first));
      if (path == "null")
        return "null";
      json += path;
      if (comma == std::string::npos)
        break;
      json += ',';
      first = comma + 1;
    }
    return json + ']';
  } else {
    return std::nullopt;
  }
  return multiple ? '[' + json + ']' : json;
}

} // namespace

Value Lowering::Get(Value subject, ValueId key, bool used) {
  if (used)
    UseExternal(subject);
  const auto data = Data(subject);
  const auto identity = std::make_tuple(data, subject.kind, key);
  const auto found = nested_lookups_.find(identity);
  if (found != nested_lookups_.end())
    return TupleResult(found->second, subject);
  if (frame_.macro && data == frame_.environment.data &&
      subject.kind == frame_.environment.kind && !dormant_branch_) {
    // The entrypoint already validated this environment. Materialize one
    // table only in macros that read it, and keep the existing macro ABI.
    auto &environment = frame_.environment;
    if (environment.parsed_members.empty()) {
      ScopedValue prologue(body_, &function_->Body());
      const auto table = ReadMembers(data);
      environment.parsed_members = table.records;
      environment.parsed_count = table.count;
    }
    subject.parsed_members = environment.parsed_members;
    subject.parsed_count = environment.parsed_count;
  }
  Value result;
  if (!subject.parsed_members.empty()) {
    result = Pair("jinja.get_members",
                  {data, subject.parsed_members, subject.parsed_count, key},
                  {"buffer", "buffer", "i64", "buffer"});
  } else {
    const auto table = MappingMembers(subject, data);
    result = Pair(
        "jinja.get_cached",
        {data, subject.kind, table.is_mapping, table.records, table.count, key},
        {"buffer", "i64", "i1", "buffer", "i64", "buffer"});
  }
  nested_lookups_.emplace(identity, result);
  return TupleResult(result, subject);
}

MemberTable Lowering::ReadMembers(ValueId data) {
  const MemberTable table{Fresh(), Fresh(), {}};
  const auto type = Fresh();
  module_.Declare({"members"},
                  {{"buffer"}, {"buffer", "i32", "i64"}, {"value"}, "json"});
  Line(table.records + ", " + type + ", " + table.count + " = func.call " +
       SymbolRef{"members"} + "(" + data +
       ") : (buffer) -> (buffer, i32, i64)");
  return table;
}

MemberTable Lowering::MappingMembers(const Value &subject, ValueId data) {
  if (!subject.parsed_members.empty())
    return {subject.parsed_members, subject.parsed_count, Bool(true)};
  const auto key = std::make_pair(data, subject.kind);
  if (const auto found = member_tables_.find(key);
      found != member_tables_.end())
    return found->second;
  const auto is_mapping = Compare("eq", subject.kind, Tag(ValueTag::Mapping));
  MemberTable table;
  if (const auto known = ConstantBool(is_mapping)) {
    table = *known ? ReadMembers(data) : MemberTable{Literal(""), I64(0), {}};
    table.is_mapping = is_mapping;
  } else {
    table = {Fresh(), Fresh(), is_mapping};
    SelectOperands(
        is_mapping, {{table.records, "buffer"}, {table.count, "i64"}},
        [&] {
          const auto parsed = ReadMembers(data);
          EmitYield({parsed.records, parsed.count}, {"buffer", "i64"});
        },
        [&] { EmitYield({Literal(""), I64(0)}, {"buffer", "i64"}); });
  }
  member_tables_.emplace(key, table);
  return table;
}

ValueId Lowering::Contains(Value container, Value item) {
  const auto data = Data(container);
  const auto key = Data(item);
  const auto restricted = container.tuple_data || item.tuple_data;
  const auto mapping_path = [&](const MemberTable &table) {
    return Call("jinja.contains_members",
                {data, table.records, table.count, key, item.kind},
                {"buffer", "buffer", "i64", "buffer", "i64"}, "i1");
  };
  if (container.known == KnownKind::Mapping &&
      (item.known == KnownKind::String || !container.parsed_members.empty() ||
       member_tables_.count({data, container.kind})))
    return mapping_path(MappingMembers(container, data));
  const auto fallback = [&] {
    if (restricted)
      return Call("jinja.contains_with_policy",
                  {data, container.kind, key, item.kind, Bool(false)},
                  {"buffer", "i64", "buffer", "i64", "i1"}, "i1");
    return Call("jinja.contains", {data, container.kind, key, item.kind},
                {"buffer", "i64", "buffer", "i64"}, "i1");
  };
  if (container.known != KnownKind::Unknown ||
      (item.known != KnownKind::String &&
       !member_tables_.count({data, container.kind})))
    return fallback();
  const auto table = MappingMembers(container, data);
  const auto present = Fresh();
  SelectOperands(
      table.is_mapping, {{present, "i1"}},
      [&] { EmitYield({mapping_path(table)}, {"i1"}); },
      [&] { EmitYield({fallback()}, {"i1"}); });
  return present;
}

Value Lowering::TupleResult(Value result, const Value &source) {
  result.tuple_data = source.tuple_data;
  return result;
}

Value Lowering::NamespaceField(const std::string &name,
                               const std::string &field, State &state) {
  const auto id = state.bindings.at(name);
  auto &object = state.namespaces.at(id);
  const auto found = object.fields.find(field);
  const auto value = found == object.fields.end() ? Undefined() : found->second;
  if (object.known_present == 1)
    return value;
  const auto fallback = state.locals.at(name);
  if (object.known_present == 0)
    return Get(fallback, Literal(field), object.may_read_external_fallback);
  return SelectValue(
      object.present, state, [&](State &) { return value; },
      [&](State &) {
        return Get(fallback, Literal(field), object.may_read_external_fallback);
      });
}

Value Lowering::Name(const std::string &name, State &state, size_t offset,
                     bool used) {
  if (name == "range") {
    Fail(offset, "range values are supported only as immediate loop iterables");
    return Undefined();
  }
  if (name == "loop" && !frame_.loops.empty() && frame_.loops.back().filtered) {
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
    return {Literal(""), Tag(ValueTag::Callable), KnownKind::Callable};
  if (name == "strftime_now") {
    RecordProtected("__loomify_strftime_now");
    const auto capability =
        Get(frame_.environment, Literal("__loomify_strftime_now"));
    const auto present = Compare("eq", capability.kind, Tag(ValueTag::Mapping));
    const auto callable = Tag(ValueTag::Callable),
               absent = Tag(ValueTag::Undefined), kind = Fresh();
    Line(kind + " = scf.select " + present + ", " + callable + ", " + absent +
         " : i64");
    return {Data(capability), kind};
  }
  return External(name, used, offset);
}

Value Lowering::Choice(ValueId condition, const Expr &yes, const Expr &no,
                       State &state) {
  return SelectValue(
      condition, state, [&](State &branch) { return Expression(yes, branch); },
      [&](State &branch) { return Expression(no, branch); });
}

// Truth consumers need only a native predicate. Keep operand-returning
// and/or in Expression, and merge lazy namespace effects through the same
// capture/descriptor machinery as value branches.

ValueId Lowering::Condition(const Expr &expr, State &state) {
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

Value Lowering::CompareOperands(std::string_view operation, Value left,
                                Value right) {
  const auto a_integer = ConstantIntegral(left);
  const auto b_integer = ConstantIntegral(right);
  if (operation == "==" || operation == "!=") {
    if (a_integer && b_integer)
      return Boolean(Bool((*a_integer == *b_integer) == (operation == "==")));
    if (left.known == KnownKind::Floating ||
        right.known == KnownKind::Floating) {
      const auto a = ConstantFloatingOperand(left);
      const auto b = ConstantFloatingOperand(right);
      if (a && b)
        return Boolean(Bool((*a == *b) == (operation == "==")));
    }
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
      return Boolean(operation == "!=" ? Not(equal) : equal);
    }
    ValueId equal;
    if (left.known == KnownKind::String && right.known == KnownKind::String) {
      equal = TextEqual(left.data, right.data);
    } else if (left.known == KnownKind::Boolean &&
               right.known == KnownKind::Boolean)
      equal = Compare("eq", left.kind, right.kind);
    else if (DisjointEqualityKinds(left.known, right.known))
      equal = Bool(false);
    else if (left.known == right.known && (left.known == KnownKind::None ||
                                           left.known == KnownKind::Undefined ||
                                           left.known == KnownKind::Callable))
      equal = Bool(true);
    else if (ProvenScalar(left.known) || ProvenScalar(right.known))
      equal = Call("jinja.equal_scalar",
                   {Data(left), left.kind, Data(right), right.kind},
                   {"buffer", "i64", "buffer", "i64"}, "i1");
    else if (left.tuple_data || right.tuple_data)
      equal =
          Call("jinja.equal_with_policy",
               {Data(left), left.kind, Data(right), right.kind, Bool(false)},
               {"buffer", "i64", "buffer", "i64", "i1"}, "i1");
    else
      equal =
          Call("jinja.equal", {Data(left), left.kind, Data(right), right.kind},
               {"buffer", "i64", "buffer", "i64"}, "i1");
    return Boolean(operation == "!=" ? Not(equal) : equal);
  }
  if (operation == "in" || operation == "not in") {
    ValueId contains;
    if (left.known == KnownKind::String && right.known == KnownKind::String) {
      const auto needle = ConstantText(left.data);
      const auto text = ConstantText(right.data);
      if (needle && text)
        contains = Bool(text->find(*needle) != std::string_view::npos);
      else
        contains = Call("jinja.string_contains", {right.data, left.data},
                        {"buffer", "buffer"}, "i1");
    } else {
      contains = Contains(right, left);
    }
    return Boolean(operation == "not in" ? Not(contains) : contains);
  }
  if (const auto predicate = kOrderingPredicates.find(operation);
      predicate != kOrderingPredicates.end()) {
    const auto a = ConstantFloatingOperand(left);
    const auto b = ConstantFloatingOperand(right);
    if (a && b) {
      if (operation == "<")
        return Boolean(Bool(*a < *b));
      if (operation == "<=")
        return Boolean(Bool(*a <= *b));
      if (operation == ">")
        return Boolean(Bool(*a > *b));
      return Boolean(Bool(*a >= *b));
    }
    const auto integral = [](KnownKind kind) {
      return kind == KnownKind::Integer || kind == KnownKind::Boolean;
    };
    if (integral(left.known) && integral(right.known))
      return Boolean(Compare(std::string(predicate->second.first),
                             ToInteger(left), ToInteger(right)));
    return Boolean(Call("jinja.compare",
                        {Data(left), left.kind, Data(right), right.kind,
                         I64(predicate->second.second)},
                        {"buffer", "i64", "buffer", "i64", "i64"}, "i1"));
  }
  return Undefined();
}

ValueId Lowering::CompareChainTail(const Expr &expr, size_t index, Value left,
                                   State &state) {
  const auto right = Expression(expr.args[index + 1], state);
  const auto test =
      Truth(CompareOperands(expr.comparison_operators[index], left, right));
  if (index + 1 == expr.comparison_operators.size())
    return test;
  return SelectPredicate(
      test, state,
      [&](State &branch) {
        return CompareChainTail(expr, index + 1, right, branch);
      },
      [&](State &) { return Bool(false); });
}

Value Lowering::Expression(const Expr &expr, State &state) {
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
    return {Literal(""), Tag(ValueTag::None), KnownKind::None};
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
    if (expr.text == "+" || expr.text == "-") {
      const bool negate = expr.text == "-";
      if (value.known == KnownKind::Integer ||
          value.known == KnownKind::Boolean || !value.native_integer.empty()) {
        if (!negate)
          return Integer(ToInteger(value));
        if (const auto integer = ConstantIntegral(value);
            integer && *integer != std::numeric_limits<int64_t>::min())
          return Integer(I64(-*integer));
        const auto scalar = ToInteger(value), zero = I64(0), negated = Fresh();
        Require(Compare("ne", scalar, I64(std::numeric_limits<int64_t>::min())),
                Literal("template integer negation exceeds signed range"));
        Line(negated + " = scalar.subi " + zero + ", " + scalar + " : i64");
        return Integer(negated);
      }
      uses_arithmetic_ |= !dormant_branch_;
      return {Call("jinja.unary_number",
                   {Data(value), value.kind, Bool(negate)},
                   {"buffer", "i64", "i1"}, "buffer"),
              Tag(ValueTag::Number),
              value.known == KnownKind::Floating ? KnownKind::Floating
                                                 : KnownKind::Unknown};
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
            return expr.text == "and" ? Expression(expr.args[1], branch) : left;
          },
          [&](State &branch) {
            return expr.text == "or" ? Expression(expr.args[1], branch) : left;
          });
    }
    const bool membership = expr.text == "in" || expr.text == "not in";
    const auto &right_expr = expr.args[1];
    if (membership && decision_facts_.empty() &&
        (right_expr.kind == Kind::List || right_expr.kind == Kind::Tuple) &&
        right_expr.args.size() <= 8 &&
        std::all_of(right_expr.args.begin(), right_expr.args.end(),
                    [](const Expr &item) {
                      return item.kind == Kind::String &&
                             Utf8PrefixLength(item.text) == item.text.size();
                    })) {
      auto contains = Bool(false);
      if (left.known == KnownKind::String)
        if (const auto value = ConstantText(left.data)) {
          const bool found = std::any_of(
              right_expr.args.begin(), right_expr.args.end(),
              [&](const auto &item) { return *value == item.text; });
          return Boolean(Bool(found != (expr.text == "not in")));
        }
      if ((left.known == KnownKind::Unknown ||
           left.known == KnownKind::String) &&
          !right_expr.args.empty()) {
        for (const auto &item : right_expr.args)
          contains = Or(contains, TextEqual(Data(left), Literal(item.text)));
        if (left.known == KnownKind::Unknown) {
          const auto is_string =
              Compare("eq", left.kind, Tag(ValueTag::String));
          const auto matches = Fresh();
          Line(matches + " = scalar.andi " + is_string + ", " + contains +
               " : i1");
          contains = matches;
        }
      }
      return Boolean(expr.text == "not in" ? Not(contains) : contains);
    }
    const auto right = Expression(right_expr, state);
    if (expr.text == "+" && (left.tuple_data || right.tuple_data)) {
      Fail(expr.offset,
           "tuple-derived addition is outside the supported list domain");
      return Undefined();
    }
    const auto a_integer = ConstantIntegral(left);
    const auto b_integer = ConstantIntegral(right);
    if (a_integer && b_integer)
      if (const auto result =
              FoldIntegerBinary(expr.text, *a_integer, *b_integer))
        return Integer(I64(*result));
    const auto integral = [](KnownKind kind) {
      return kind == KnownKind::Integer || kind == KnownKind::Boolean;
    };
    const bool integers = integral(left.known) && integral(right.known);
    if (expr.text == "+") {
      if ((integral(left.known) || !left.native_integer.empty()) &&
          (integral(right.known) || !right.native_integer.empty()))
        return Integer(Call("jinja.add_integer",
                            {ToInteger(left), ToInteger(right)}, {"i64", "i64"},
                            "i64"));
      if (left.known == KnownKind::String && right.known == KnownKind::String)
        return {Concat(Data(left), Data(right)), Tag(ValueTag::String),
                KnownKind::String};
      uses_arithmetic_ |= !dormant_branch_;
      auto result = Pair("jinja.add_value",
                         {Data(left), left.kind, Data(right), right.kind},
                         {"buffer", "i64", "buffer", "i64"});
      // These checked paths can succeed only with the same two sequence
      // kinds. Keep the successful tag visible to subsequent consumers.
      if (left.known == KnownKind::List || right.known == KnownKind::List)
        SetKnownResultKind(result, KnownKind::List);
      else if (left.known == KnownKind::String ||
               right.known == KnownKind::String)
        SetKnownResultKind(result, KnownKind::String);
      else if (left.known == KnownKind::Floating ||
               right.known == KnownKind::Floating)
        SetKnownResultKind(result, KnownKind::Floating);
      return result;
    }
    if (expr.text == "~")
      return {Concat(ToString(left), ToString(right)), Tag(ValueTag::String),
              KnownKind::String};
    if (expr.text == "%" && integers)
      return Integer(Call("jinja.remainder",
                          {ToInteger(left), ToInteger(right)}, {"i64", "i64"},
                          "i64"));
    static const std::map<std::string_view, int64_t> numeric_operations{
        {"*", 0}, {"/", 1}, {"//", 2}, {"**", 3}, {"-", 5}, {"%", 6}};
    if (const auto op = numeric_operations.find(expr.text);
        op != numeric_operations.end() && !(integers && expr.text == "-")) {
      uses_arithmetic_ |= !dormant_branch_;
      auto known = KnownKind::Unknown;
      if (expr.text == "/" || left.known == KnownKind::Floating ||
          right.known == KnownKind::Floating) {
        known = KnownKind::Floating;
      } else if (integers &&
                 (expr.text != "**" || (b_integer && *b_integer >= 0))) {
        known = KnownKind::Integer;
      }
      return {Call("jinja.binary_number",
                   {Data(left), left.kind, Data(right), right.kind,
                    I64(op->second)},
                   {"buffer", "i64", "buffer", "i64", "i64"}, "buffer"),
              Tag(ValueTag::Number), known};
    }
    if (IsComparison(expr.text))
      return CompareOperands(expr.text, left, right);
    if (expr.text == "-") {
      const auto a = ToInteger(left), b = ToInteger(right), result = Fresh();
      Line(result + " = scalar.subi " + a + ", " + b + " : i64");
      const auto a_negative = Compare("slt", a, I64(0));
      const auto b_negative = Compare("slt", b, I64(0));
      const auto r_negative = Compare("slt", result, I64(0));
      const auto different = Fresh(), changed = Fresh(), overflow = Fresh();
      Line(different + " = scalar.cmpi ne, " + a_negative + ", " + b_negative +
           " : i1");
      Line(changed + " = scalar.cmpi ne, " + a_negative + ", " + r_negative +
           " : i1");
      Line(overflow + " = scalar.andi " + different + ", " + changed + " : i1");
      Require(Not(overflow),
              Literal("template integer subtraction exceeds signed range"));
      return Integer(result);
    }
    break;
  }
  case Kind::CompareChain: {
    if (expr.args.size() < 3 || expr.args.size() > 128 ||
        expr.comparison_operators.size() != expr.args.size() - 1 ||
        !std::all_of(expr.comparison_operators.begin(),
                     expr.comparison_operators.end(), IsComparison)) {
      Fail(expr.offset, "malformed chained comparison");
      return Undefined();
    }
    const auto left = Expression(expr.args[0], state);
    return Boolean(CompareChainTail(expr, 0, left, state));
  }
  case Kind::Conditional:
    return Choice(Condition(expr.args[0], state), expr.args[1], expr.args[2],
                  state);
  case Kind::GetAttr:
    if (ProjectedRoot(expr.args[0]))
      return ProjectedValue(expr.text);
    if (expr.args[0].kind == Kind::Name &&
        state.bindings.count(expr.args[0].text))
      return NamespaceField(expr.args[0].text, expr.text, state);
    if (expr.args[0].kind == Kind::Name && expr.args[0].text == "loop" &&
        !frame_.loops.empty())
      return LoopAttribute(expr, state);
    return Get(Expression(expr.args[0], state), Literal(expr.text));
  case Kind::GetItem: {
    if (ProjectedRoot(expr.args[0]) && expr.args[1].kind == Kind::String)
      return ProjectedValue(expr.args[1].text);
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
      Line(ordinal + " = scf.select " +
           Compare("eq", key.kind, Tag(ValueTag::True)) + ", " + yes + ", " +
           no + " : i64");
      return TupleResult(Pair("jinja.index", {Data(value), value.kind, ordinal},
                              {"buffer", "i64", "i64"}),
                         value);
    }
    if (key.known == KnownKind::None || key.known == KnownKind::Undefined ||
        key.known == KnownKind::List || key.known == KnownKind::Tuple ||
        key.known == KnownKind::Mapping) {
      // JSON objects have string keys, and sequences have integral indices.
      // A bad key is missing, but a missing subject must still raise.
      Require(Compare("ne", value.kind, Tag(ValueTag::Undefined)),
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
    const auto begin = Expression(expr.args[1], state);
    const auto end = Expression(expr.args[2], state);
    const auto step = Expression(expr.args[3], state);
    const auto begin_integer = ConstantIntegral(begin);
    const auto end_integer = ConstantIntegral(end);
    const bool contiguous =
        (step.known == KnownKind::None || ConstantIntegral(step) == 1) &&
        (begin.known == KnownKind::None || begin_integer) &&
        (end.known == KnownKind::None || end_integer);
    auto result =
        contiguous
            ? Pair("jinja.slice",
                   {Data(value), value.kind, I64(begin_integer.value_or(0)),
                    I64(end_integer.value_or(
                        std::numeric_limits<int64_t>::max()))},
                   {"buffer", "i64", "i64", "i64"})
            : Pair("jinja.slice_checked",
                   {Data(value), value.kind, Data(begin), begin.kind, Data(end),
                    end.kind, Data(step), step.kind},
                   {"buffer", "i64", "buffer", "i64", "buffer", "i64", "buffer",
                    "i64"});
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

Value Lowering::LoopRow(const Loop &loop, ValueId ordinal) {
  if (!loop.range_start.empty())
    return Integer(Call("jinja.range_at",
                        {loop.range_start, loop.range_step, ordinal},
                        {"i64", "i64", "i64"}, "i64"));
  if (!loop.members.empty() && loop.is_list.empty())
    return TupleResult(
        Pair("jinja.member",
             {Data(loop.sequence), loop.members, loop.count, ordinal},
             {"buffer", "buffer", "i64", "i64"}),
        loop.sequence);
  const auto data = Data(loop.sequence);
  const auto string_row = [&] {
    return Call("jinja.string_at", {data, ordinal}, {"buffer", "i64"},
                "buffer");
  };
  if (loop.members.empty())
    return TupleResult({string_row(), Tag(ValueTag::String), KnownKind::String},
                       loop.sequence);
  const Value result{Fresh(), Fresh()};
  SelectOperands(
      loop.is_list, {{result.data, "buffer"}, {result.kind, "i64"}},
      [&] {
        const auto row =
            Pair("jinja.member", {data, loop.members, loop.count, ordinal},
                 {"buffer", "buffer", "i64", "i64"});
        EmitYield({row.data, row.kind}, {"buffer", "i64"});
      },
      [&] {
        EmitYield({string_row(), Tag(ValueTag::String)}, {"buffer", "i64"});
      });
  return TupleResult(result, loop.sequence);
}

Value Lowering::LoopAttribute(const Expr &expr, State &state) {
  const auto loop = frame_.loops.back();
  const bool total = expr.text == "length" || expr.text == "revindex" ||
                     expr.text == "revindex0";
  const bool peek = expr.text == "last" || expr.text == "nextitem";
  if (loop.filtered && (total || peek)) {
    if (!loop.filter_scope) {
      Fail(expr.offset, "missing filtered-loop lookahead frame");
      return Undefined();
    }
    EnsureFilteredRows(loop, state, total);
    const auto progress =
        state.loop_progress.at(loop.filter_scope->progress_id);
    if (peek) {
      const auto available = LoopHasPending(progress);
      if (expr.text == "last")
        return Boolean(Not(available));
      return TupleResult(
          SelectValue(
              available, state,
              [&](State &) { return LoopRow(loop, PendingOrdinal(progress)); },
              [&](State &) { return Undefined(); }),
          loop.sequence);
    }
    const auto bytes = Fresh(), bytes64 = Fresh(), remaining = Fresh();
    Line(bytes + " = index.sub " + progress.pending.used + ", " +
         progress.head + " : offset");
    Line(bytes64 + " = index.cast " + bytes + " : offset to i64");
    Line(remaining + " = scalar.divui " + bytes64 + ", " + I64(8) + " : i64");
    if (expr.text == "revindex0")
      return Integer(remaining);
    const auto including_current = Fresh();
    Line(including_current + " = scalar.addi " + remaining + ", " + I64(1) +
         " : i64");
    if (expr.text == "revindex")
      return Integer(including_current);
    const auto length = Fresh();
    Line(length + " = scalar.addi " + including_current + ", " + loop.position +
         " : i64");
    return Integer(length);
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
    auto position = loop.previous_raw;
    if (!loop.filtered) {
      position = Fresh();
      Line(position + " = scalar." +
           (expr.text == "previtem" ? "subi " : "addi ") + loop.position +
           ", " + one + " : i64");
    }
    const auto exists = expr.text == "previtem"
                            ? Compare("sgt", loop.position, I64(0))
                            : Compare("slt", position, loop.count);
    Value result{Fresh(), Fresh()};
    auto yes = CaptureBranch([&] {
      const auto value = LoopRow(loop, position);
      EmitYield({Data(value), value.kind}, {"buffer", "i64"});
    });
    auto no = CaptureBranch([&] {
      const auto absent = Undefined();
      EmitYield({Data(absent), absent.kind}, {"buffer", "i64"});
    });
    body_->Emit(IfRegion{exists,
                         {{result.data, "buffer"}, {result.kind, "i64"}},
                         std::move(yes),
                         std::move(no)});
    result.tuple_data = loop.sequence.tuple_data;
    return result;
  }
  Fail(expr.offset, "unsupported loop attribute: " + expr.text);
  return Undefined();
}

Value Lowering::Test(const Expr &expr, State &state) {
  const bool equality = expr.text == "eq" || expr.text == "equalto";
  const bool membership = expr.text == "in";
  const bool divisible = expr.text == "divisibleby";
  if (equality || membership || divisible) {
    const auto keyword = KeywordAt(expr, 1);
    if (expr.args.size() != 2 ||
        (!keyword.empty() && !((membership && keyword == "seq") ||
                               (divisible && keyword == "num")))) {
      Fail(expr.offset, "invalid arguments for test: " + expr.text);
      return Undefined();
    }
    const auto subject = Expression(expr.args[0], state);
    const auto argument = Expression(expr.args[1], state);
    if (!divisible)
      return CompareOperands(equality ? "==" : "in", subject, argument);
    uses_arithmetic_ |= !dormant_branch_;
    return Boolean(
        Call("jinja.divisible",
             {Data(subject), subject.kind, Data(argument), argument.kind},
             {"buffer", "i64", "buffer", "i64"}, "i1"));
  }
  if (expr.args.size() != 1) {
    Fail(expr.offset, "this test does not accept arguments: " + expr.text);
    return Undefined();
  }
  if (expr.args[0].kind == Expr::Kind::Name &&
      state.bindings.count(expr.args[0].text) &&
      (expr.text == "defined" || expr.text == "undefined")) {
    const auto &name = expr.args[0].text;
    const auto &object = state.namespaces.at(state.bindings.at(name));
    const auto fallback = Compare("ne", state.locals.at(name).kind,
                                  Tag(ValueTag::Undefined)),
               defined = Fresh();
    Line(defined + " = scalar.ori " + object.present + ", " + fallback +
         " : i1");
    return Boolean(expr.text == "defined" ? defined : Not(defined));
  }
  const auto value = Expression(expr.args[0], state);
  if (expr.text == "integer" || expr.text == "float") {
    const bool integer_test = expr.text == "integer";
    if (!value.native_integer.empty())
      return Boolean(integer_test ? (value.native_integer_present.empty()
                                         ? Bool(true)
                                         : value.native_integer_present)
                                  : Bool(false));
    if (value.known != KnownKind::Unknown)
      return Boolean(Bool(value.known == (integer_test ? KnownKind::Integer
                                                       : KnownKind::Floating)));
    const auto number = Compare("eq", value.kind, Tag(ValueTag::Number));
    return Boolean(SelectPredicate(
        number, state,
        [&](State &) {
          const auto integer =
              Call("jinja.is_integer", {Data(value)}, {"buffer"}, "i1");
          return integer_test ? integer : Not(integer);
        },
        [&](State &) { return Bool(false); }));
  }
  if (expr.text == "even" || expr.text == "odd") {
    uses_arithmetic_ |= !dormant_branch_;
    return Boolean(Call("jinja.number_parity",
                        {Data(value), value.kind, Bool(expr.text == "odd")},
                        {"buffer", "i64", "i1"}, "i1"));
  }
  std::vector<ValueTag> kinds;
  if (expr.text == "defined")
    return Boolean(value.known == KnownKind::Unknown
                       ? Compare("ne", value.kind, Tag(ValueTag::Undefined))
                       : Bool(value.known != KnownKind::Undefined));
  if (expr.text == "undefined")
    kinds = {ValueTag::Undefined};
  else if (expr.text == "none")
    kinds = {ValueTag::None};
  else if (expr.text == "string")
    kinds = {ValueTag::String};
  else if (expr.text == "mapping")
    kinds = {ValueTag::Mapping};
  // Default Jinja Undefined supplies an empty iterator. The original Llama
  // tool-content branch consequently reaches tojson, which rejects Undefined.
  else if (expr.text == "iterable" || expr.text == "sequence")
    kinds = {ValueTag::String, ValueTag::Mapping, ValueTag::List,
             ValueTag::Undefined};
  else if (expr.text == "number")
    kinds = {ValueTag::Number, ValueTag::True, ValueTag::False};
  else if (expr.text == "boolean")
    kinds = {ValueTag::True, ValueTag::False};
  else if (expr.text == "true")
    kinds = {ValueTag::True};
  else if (expr.text == "false")
    kinds = {ValueTag::False};
  else {
    Fail(expr.offset, "unsupported value test: " + expr.text);
    return Undefined();
  }
  std::optional<ValueTag> known = ExactTag(value.known);
  if (value.known == KnownKind::Boolean) {
    if (const auto truth = ConstantBool(value.native_predicate))
      known = *truth ? ValueTag::True : ValueTag::False;
    else {
      const bool accepts_true =
          std::find(kinds.begin(), kinds.end(), ValueTag::True) != kinds.end();
      const bool accepts_false =
          std::find(kinds.begin(), kinds.end(), ValueTag::False) != kinds.end();
      if (accepts_true == accepts_false)
        return Boolean(Bool(accepts_true));
      return Boolean(
          Compare("eq", value.kind,
                  Tag(accepts_true ? ValueTag::True : ValueTag::False)));
    }
  }
  if (known)
    return Boolean(
        Bool(std::find(kinds.begin(), kinds.end(), *known) != kinds.end()));
  auto condition = Bool(false);
  for (ValueTag kind : kinds)
    condition = Or(condition, Compare("eq", value.kind, Tag(kind)));
  return Boolean(condition);
}

Value Lowering::CollectionConsumer(const Expr &expr, State &state) {
  const auto &subject = expr.args[0];
  if (subject.args.empty()) {
    Fail(subject.offset, "collection filter needs a subject");
    return Undefined();
  }
  const bool joined = expr.text == "join";
  if ((!joined && expr.args.size() != 1) ||
      (joined && (expr.args.size() > 2 ||
                  (expr.args.size() == 2 && !KeywordAt(expr, 1).empty() &&
                   KeywordAt(expr, 1) != "d")))) {
    Fail(expr.offset, "collection consumer accepts only the join delimiter");
    return Undefined();
  }

  const bool map = subject.text == "map";
  const int64_t producer = map ? 0 : subject.text == "select" ? 1 : 2;
  int64_t mode = 0;
  std::optional<std::string> path;
  const Expr *argument = nullptr;
  const Expr *fallback = nullptr;
  if (map) {
    if (subject.args.size() == 2 && KeywordAt(subject, 1).empty() &&
        subject.args[1].kind == Expr::Kind::String) {
      static const std::map<std::string_view, int64_t> filters{
          {"upper", 1}, {"lower", 2}, {"trim", 3}, {"string", 4}, {"float", 5}};
      const auto filter = filters.find(subject.args[1].text);
      if (filter == filters.end()) {
        Fail(subject.offset,
             "unsupported unary map filter: " + subject.args[1].text);
        return Undefined();
      }
      mode = filter->second;
    } else {
      const Expr *attribute = nullptr;
      for (size_t i = 1; i < subject.args.size(); ++i) {
        const auto name = KeywordAt(subject, i);
        auto **slot = name == "attribute" ? &attribute
                      : name == "default" ? &fallback
                                          : nullptr;
        if (!slot || *slot) {
          Fail(subject.offset,
               "map requires a supported literal filter or attribute path");
          return Undefined();
        }
        *slot = &subject.args[i];
      }
      if (!attribute || !(path = EncodeAttribute(*attribute, false))) {
        Fail(subject.offset, "map requires a literal attribute path");
        return Undefined();
      }
    }
  } else if (subject.args.size() > 1) {
    if (subject.args[1].kind != Expr::Kind::String ||
        !KeywordAt(subject, 1).empty()) {
      Fail(subject.offset, subject.text + " requires a literal test name");
      return Undefined();
    }
    static const std::map<std::string_view, int64_t> tests{
        {"equalto", 1}, {"defined", 2}, {"undefined", 3}, {"none", 4},
        {"string", 5},  {"mapping", 6}, {"sequence", 7}};
    const auto test = tests.find(subject.args[1].text);
    if (test == tests.end()) {
      Fail(subject.offset,
           "unsupported " + subject.text + " test: " + subject.args[1].text);
      return Undefined();
    }
    mode = test->second;
    const bool equality = mode == 1;
    if (subject.args.size() != (equality ? 3u : 2u) ||
        (equality && !KeywordAt(subject, 2).empty())) {
      Fail(subject.offset,
           subject.text + " test argument count or keyword is unsupported");
      return Undefined();
    }
    if (equality)
      argument = &subject.args[2];
  }

  const Value absent{Literal(""), Tag(ValueTag::None), KnownKind::None};
  const auto input = Expression(subject.args[0], state);
  const auto arg = argument ? Expression(*argument, state)
                   : path   ? String(*path)
                            : absent;
  const auto default_value = fallback ? Expression(*fallback, state) : absent;
  const auto delimiter = joined && expr.args.size() == 2
                             ? ToString(Expression(expr.args[1], state))
                             : Literal("");
  uses_collections_ |= !dormant_branch_;
  const bool allow_containers = !input.tuple_data && !arg.tuple_data;
  auto result =
      Pair("jinja.consume_collection",
           {Data(input), input.kind, I64(producer), I64(mode), Data(arg),
            arg.kind, Data(default_value), default_value.kind,
            Bool(allow_containers), Bool(joined), delimiter},
           {"buffer", "i64", "i64", "i64", "buffer", "i64", "buffer", "i64",
            "i1", "i1", "buffer"});
  SetKnownResultKind(result, joined ? KnownKind::String : KnownKind::List);
  if (!joined && (!map || path))
    result.tuple_data = input.tuple_data || default_value.tuple_data;
  return result;
}

Value Lowering::Filter(const Expr &expr, State &state) {
  if (expr.args.empty()) {
    Fail(expr.offset, "filter needs a subject");
    return Undefined();
  }
  const auto &subject = expr.args[0];
  if ((expr.text == "list" || expr.text == "join") &&
      subject.kind == Expr::Kind::Filter &&
      (subject.text == "map" || subject.text == "select" ||
       subject.text == "reject"))
    return CollectionConsumer(expr, state);
  if (expr.text == "map" || expr.text == "select" || expr.text == "reject") {
    Fail(expr.offset,
         expr.text +
             " iterator requires an immediate join or explicit list consumer");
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
    uses_casing_ |= !dormant_branch_;
    return {Call("jinja." + expr.text, {Data(value), value.kind},
                 {"buffer", "i64"}, "buffer"),
            Tag(ValueTag::String), KnownKind::String};
  }
  if (expr.text == "sort") {
    static constexpr std::array<std::string_view, 3> names{
        "reverse", "case_sensitive", "attribute"};
    std::array<const Expr *, names.size()> bound{};
    std::array<Value, names.size()> supplied;
    size_t positional = 0;
    bool named = false;
    std::string paths = "[]";
    for (size_t i = 1; i < expr.args.size(); ++i) {
      const auto keyword = KeywordAt(expr, i);
      size_t slot;
      if (keyword.empty()) {
        slot = named ? names.size() : positional++;
      } else {
        named = true;
        slot = std::find(names.begin(), names.end(), keyword) - names.begin();
      }
      if (slot >= names.size() || bound[slot]) {
        Fail(expr.offset, "invalid or repeated sort option");
        return Undefined();
      }
      bound[slot] = &expr.args[i];
      if (slot == 2) {
        const auto encoded = EncodeAttribute(expr.args[i], true);
        if (!encoded) {
          Fail(expr.offset, "sort requires a literal attribute path");
          return Undefined();
        }
        paths = *encoded;
      } else {
        supplied[slot] = Expression(expr.args[i], state);
      }
    }
    const auto reverse = bound[0] ? Truth(supplied[0]) : Bool(false);
    const auto sensitive = bound[1] ? Truth(supplied[1]) : Bool(false);
    uses_collections_ |= !dormant_branch_;
    auto result = TupleResult(
        Pair("jinja.sort",
             {Data(value), value.kind, I64(paths == "[]" ? 0 : 1),
              Literal(paths), sensitive, reverse, Bool(!value.tuple_data)},
             {"buffer", "i64", "i64", "buffer", "i1", "i1", "i1"}),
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
    uses_collections_ |= !dormant_branch_;
    auto result = TupleResult(
        Pair(sensitive ? "jinja.dictsort_sensitive" : "jinja.dictsort",
             {Data(value), value.kind}, {"buffer", "i64"}),
        value);
    SetKnownResultKind(result, KnownKind::List);
    return result;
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
          keyword.empty()
              ? positional++
              : std::find(names.begin(), names.end(), keyword) - names.begin();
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
      arguments[2] = {Literal("-1"), Tag(ValueTag::Number), KnownKind::Integer};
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
    auto result =
        TupleResult(Pair("jinja.items", {Data(value), value.kind, Bool(true)},
                         {"buffer", "i64", "i1"}),
                    value);
    SetKnownResultKind(result, KnownKind::List);
    return result;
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
    // Arguments have already been evaluated in source order. The helper does
    // not coerce its option when the subject is Undefined.
    const auto enabled = ConstantTruth(boolean);
    Value result;
    if (value.known == KnownKind::Undefined)
      result = fallback;
    else if (value.known != KnownKind::Unknown && enabled) {
      result = *enabled
                   ? SelectValue(
                         Truth(value), state, [&](State &) { return value; },
                         [&](State &) { return fallback; })
                   : value;
    } else {
      result = Pair("jinja.default",
                    {Data(value), value.kind, Data(fallback), fallback.kind,
                     Data(boolean), boolean.kind},
                    {"buffer", "i64", "buffer", "i64", "buffer", "i64"});
      SetKnownResultKind(result, MergeKind(value, fallback));
    }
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
    return {ToString(value), Tag(ValueTag::String), KnownKind::String};
  if (expr.text == "string" && expr.args.size() == 1)
    return {ToString(value), Tag(ValueTag::String), KnownKind::String};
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
            Tag(ValueTag::String), KnownKind::String};
  }
  Fail(expr.offset, "unsupported filter or arguments: " + expr.text);
  return Undefined();
}

Value Lowering::Replace(const Value &subject,
                        const std::vector<Value> &arguments, bool method) {
  auto result = Pair("jinja.replace",
                     {Data(subject), subject.kind, Data(arguments[0]),
                      arguments[0].kind, Data(arguments[1]), arguments[1].kind,
                      Data(arguments[2]), arguments[2].kind, Bool(method)},
                     {"buffer", "i64", "buffer", "i64", "buffer", "i64",
                      "buffer", "i64", "i1"});
  SetKnownResultKind(result, KnownKind::String);
  return result;
}

Value Lowering::Function(const Expr &expr, State &state) {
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
      Require(Compare("ne", subject.kind, Tag(ValueTag::Undefined)),
              Literal("cannot access a member of Undefined"));
    std::vector<Value> args;
    for (size_t i = 1; i < expr.args.size(); ++i)
      args.push_back(Expression(expr.args[i], state));
    if (method.text == "replace" && (args.size() == 2 || args.size() == 3)) {
      if (args.size() == 2)
        args.push_back(
            {Literal("-1"), Tag(ValueTag::Number), KnownKind::Integer});
      return Replace(subject, args, true);
    }
    if (method.text == "items" && args.empty()) {
      if (items_expression_ != &expr) {
        Fail(expr.offset,
             "items views are supported only as immediate loop iterables");
        return Undefined();
      }
      auto result = TupleResult(Pair("jinja.items",
                                     {Data(subject), subject.kind, Bool(false)},
                                     {"buffer", "i64", "i1"}),
                                subject);
      SetKnownResultKind(result, KnownKind::List);
      return result;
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
      const auto chars = args.empty() ? Value{Literal(""), Tag(ValueTag::None),
                                              KnownKind::None}
                                      : args[0];
      auto result =
          // Only the parser-owned renderer has a validated source and JSON
          // input boundary. Recipes may bind arbitrary byte buffers.
          Pair(product_ == LoweringProduct::Renderer ? "jinja.strip_utf8"
                                                     : "jinja.strip",
               {Data(subject), subject.kind, Data(chars), chars.kind,
                Bool(method.text != "rstrip"), Bool(method.text != "lstrip")},
               {"buffer", "i64", "buffer", "i64", "i1", "i1"});
      SetKnownResultKind(result, KnownKind::String);
      return result;
    }
    if (method.text == "get" && (args.size() == 1 || args.size() == 2)) {
      const auto fallback =
          args.size() == 2
              ? args[1]
              : Value{Literal(""), Tag(ValueTag::None), KnownKind::None};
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
    Require(Compare("eq", capability.kind, Tag(ValueTag::Callable)),
            Literal("strftime_now is undefined"));
    const Value object{Data(capability), Tag(ValueTag::Mapping),
                       KnownKind::Mapping};
    const auto format = Get(object, Literal("format"));
    const auto expected = String(expr.args[1].text);
    const auto valid =
        Call("jinja.equal",
             {Data(format), format.kind, Data(expected), expected.kind},
             {"buffer", "i64", "buffer", "i64"}, "i1");
    Require(valid, Literal("unsupported supplied date format"));
    auto result = Get(object, Literal("result"));
    Require(Compare("eq", result.kind, Tag(ValueTag::String)),
            Literal("supplied date result must be a string"));
    SetKnownResultKind(result, KnownKind::String);
    return result;
  }
  Fail(expr.offset, "unsupported call or arguments: " + name);
  return Undefined();
}

bool Lowering::AppendIntegerJson(std::string_view text, bool negate,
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

bool Lowering::AppendLiteralJson(const Expr &expr, std::string &json,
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

Value Lowering::Collection(const Expr &expr, State &state) {
  const bool mapping = expr.kind == Expr::Kind::Dict;
  const auto kind = mapping                          ? KnownKind::Mapping
                    : expr.kind == Expr::Kind::Tuple ? KnownKind::Tuple
                                                     : KnownKind::List;
  bool tuple_data = expr.kind == Expr::Kind::Tuple;
  // Decision captures can specialize an otherwise literal child.
  if (decision_facts_.empty()) {
    std::string literal;
    if (AppendLiteralJson(expr, literal, tuple_data))
      return {Literal(literal),
              Tag(mapping ? ValueTag::Mapping : ValueTag::List), kind,
              tuple_data};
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
  return {FinishBuffer(json), Tag(mapping ? ValueTag::Mapping : ValueTag::List),
          kind, tuple_data};
}

} // namespace hrx::jinja::internal
