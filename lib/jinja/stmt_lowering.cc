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

// Prove the actual AST has no observable main text. Captures and macros
// own independent string frames; direct lowerer callers receive the same
// conservative check as analyzed products. Even whitespace keeps text mode.

bool Lowering::NativeOutput(const std::vector<Node> &nodes, bool pairs) {
  for (const auto &node : nodes) {
    switch (node.kind) {
    case Node::Kind::Text:
      if (!node.text.empty())
        return false;
      break;
    case Node::Kind::Output: {
      const auto &expr = node.expression;
      const bool raises = expr.kind == Expr::Kind::Call && !expr.args.empty() &&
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

bool Lowering::TextOutput(const State &state) {
  return state.output_role == OutputRole::Text;
}

std::string
Lowering::ResultAssignment(const std::vector<std::string> &outputs) {
  return outputs.empty() ? "" : Join(outputs) + " = ";
}

void Lowering::OutputValues(const State &state,
                            std::vector<std::string> *values,
                            std::vector<std::string> *types) {
  if (TextOutput(state)) {
    values->push_back(state.output.buffer);
    values->push_back(state.output.used);
    types->push_back("buffer");
    types->push_back("offset");
  }
}

void Lowering::EmitYield(const std::vector<std::string> &values,
                         const std::vector<std::string> &types) {
  Line(values.empty() ? "scf.yield"
                      : "scf.yield " + Join(values) + " : " + Join(types));
}

void Lowering::SetOutput(State &state, BufferBuilder output) {
  state.output = std::move(output);
  state.output_pieces.clear();
  state.queued_extent.clear();
}

BufferBuilder Lowering::EmptyBuffer() {
  const auto zero = Fresh();
  Line(zero + " = index.constant 0 : offset");
  return {Literal(""), zero};
}

void Lowering::StartOutput(State &state) {
  state.output_role = OutputRole::Text;
  SetOutput(state, EmptyBuffer());
}

std::string Lowering::OffsetAsI64(const std::string &offset) {
  const auto result = Fresh();
  Line(result + " = index.cast " + offset + " : offset to i64");
  return result;
}

std::string Lowering::BufferLength(const std::string &buffer) {
  const auto length = Fresh();
  Line(length + " = buffer.length " + buffer);
  return OffsetAsI64(length);
}

BufferBuilder Lowering::BufferCall(const std::string &name,
                                   const std::vector<std::string> &arguments,
                                   const std::vector<std::string> &types) {
  Declare(name, types, {"buffer", "offset"});
  BufferBuilder result{Fresh(), Fresh()};
  Line(result.buffer + ", " + result.used + " = func.call @" + name + "(" +
       Join(arguments) + ") : (" + Join(types) + ") -> (buffer, offset)");
  return result;
}

BufferBuilder Lowering::AppendBuffer(const BufferBuilder &output,
                                     const std::string &piece) {
  return BufferCall("jinja.buf_append", {output.buffer, output.used, piece},
                    {"buffer", "offset", "buffer"});
}

std::string Lowering::FinishBuffer(const BufferBuilder &output) {
  return Call("jinja.buf_finish", {output.buffer, output.used},
              {"buffer", "offset"}, "buffer");
}

void Lowering::FlushOutput(State &state) {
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
                       {"buffer", "offset", "i64", "buffer", "buffer", "buffer",
                        "buffer", "buffer", "buffer", "buffer"}));
}

void Lowering::AppendOutput(State &state, const std::string &piece) {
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

State Lowering::NamespaceSubset(const State &state,
                                const std::set<size_t> &ids) {
  State selected;
  for (const auto id : ids)
    selected.namespaces[id] = state.namespaces.at(id);
  return selected;
}

bool Lowering::Constructor(const Node &node) {
  return node.kind == Node::Kind::Set &&
         node.expression.kind == Expr::Kind::Call &&
         !node.expression.args.empty() &&
         node.expression.args[0].kind == Expr::Kind::Name &&
         node.expression.args[0].text == "namespace";
}

size_t Lowering::NamespaceId(const Node &node) const {
  return namespace_ids_.at(&node);
}

void Lowering::GatherNamespaces(const std::vector<Node> &nodes) {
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

void Lowering::Prebind(const std::vector<Node> &nodes, State &state) {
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

void Lowering::ResetLoopNamespaces(const std::vector<Node> &nodes,
                                   State &state) {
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

void Lowering::NamespaceValues(const State &state,
                               std::vector<std::string> *values,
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

State Lowering::NamespaceResults(const State &state,
                                 std::vector<std::string> *values,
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

std::set<size_t> Lowering::ChangedNamespaces(const State &incoming,
                                             const State &yes,
                                             const State &no) {
  const auto same_value = [](const Value &a, const Value &b) {
    return a.data == b.data && a.kind == b.kind && a.known == b.known &&
           a.tuple_data == b.tuple_data &&
           a.native_integer == b.native_integer &&
           a.native_predicate == b.native_predicate &&
           a.parsed_members == b.parsed_members &&
           a.parsed_count == b.parsed_count &&
           a.native_integer_present == b.native_integer_present;
  };
  const auto same = [&](const State::Namespace &a, const State::Namespace &b) {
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

void Lowering::MergeNamespaces(State &state, State result, const State &yes,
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

void Lowering::Assigned(const std::vector<Node> &nodes,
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

void Lowering::EmitIf(const Node &node, State &state) {
  const auto condition = Condition(node.expression, state);
  EmitIf(node, node.otherwise, condition, state);
}

void Lowering::EmitIf(const Node &node, const std::vector<Node> &otherwise,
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
    Fail(node.offset, "conditional namespace aliases have ambiguous identity");
  state.bindings = yes.bindings;
  MergeNamespaces(state, std::move(merged), yes, no);
  for (auto &[name, result] : results) {
    result.known = MergeKind(yes.locals.at(name), no.locals.at(name));
    result.tuple_data =
        yes.locals.at(name).tuple_data || no.locals.at(name).tuple_data;
    for (const auto *branch : {&yes, &no}) {
      const auto external = external_values_.find(branch->locals.at(name).data);
      if (external != external_values_.end())
        external_values_[result.data] = external->second;
    }
    state.locals[name] = result;
    if (state.module_frame)
      state.module_locals[name] = result;
  }
}

void Lowering::Yield(State &state, const std::set<std::string> &names,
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

void Lowering::EmitLoop(const Node &node, State &state) {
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
      Fail(iterable.offset, "range requires one to three positional arguments");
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
    const auto input = [&] {
      ScopedValue items(items_expression_, &node.expression);
      return Expression(node.expression, state);
    }();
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
      sequence = TupleResult(
          Pair("jinja.iteration", {Data(input), input.kind}, {"buffer", "i64"}),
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
  const auto body = [&] {
    ScopedValue iteration_lookups(nested_lookups_);
    return CaptureBranch([&] {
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
        LoopScope loop(frame_.loops, iteration);
        EmitIf(node, {}, condition, inner);
        if (track_accepted) {
          any_accepted = Fresh();
          Line(any_accepted + " = scalar.ori " + prior_accepted + ", " +
               condition + " : i1");
        }
      } else {
        LoopScope loop(frame_.loops, iteration);
        EmitNodes(node.body, inner);
      }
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
  }();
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

bool Lowering::PairOutput(const State &state) const {
  return selector_ && !frame_.macro && state.selector_output;
}

void Lowering::EmitNodes(const std::vector<Node> &nodes, State &state) {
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
          const auto parsed = std::from_chars(
              value.text.data(), value.text.data() + value.text.size(), scalar);
          if (value.kind != Expr::Kind::Integer || parsed.ec != std::errc{} ||
              parsed.ptr != value.text.data() + value.text.size()) {
            Fail(value.offset, "selector results require i64 integer literals");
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
      state.locals[node.text] = {FinishBuffer(inner.output),
                                 Tag(ValueTag::String), KnownKind::String};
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

} // namespace hrx::jinja::internal
