// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_LOOM_BUILDER_H_
#define HRX_SOLUTIONS_LIB_JINJA_LOOM_BUILDER_H_

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace hrx::jinja::internal {

// Values have function-local identity. A default value means no operand.
struct ValueId {
  size_t index = 0;

  bool empty() const { return index == 0; }
  friend bool operator==(ValueId a, ValueId b) { return a.index == b.index; }
  friend bool operator!=(ValueId a, ValueId b) { return !(a == b); }
  friend bool operator<(ValueId a, ValueId b) { return a.index < b.index; }
};

struct SymbolRef {
  std::string name;
};

using ValueAliases = std::map<ValueId, ValueId>;
using SymbolAliases = std::map<std::string, std::string>;

// The lowering supplies operation spelling. Its operands and module symbols
// remain distinct from the spelling until serialization.
class LoomText {
public:
  LoomText() = default;
  LoomText(const char *text);
  LoomText(std::string_view text);
  LoomText(std::string text);
  LoomText(ValueId value);
  LoomText(SymbolRef symbol);

  LoomText &operator+=(LoomText other);
  bool empty() const { return parts_.empty(); }

  void Write(std::string &out, const std::vector<std::string> &value_names,
             const ValueAliases &values, const SymbolAliases &symbols) const;
  LoomText Relocated(const SymbolAliases &symbols) const;

private:
  using Part = std::variant<std::string, ValueId, SymbolRef>;
  std::vector<Part> parts_;
};

LoomText operator+(LoomText left, LoomText right);

struct ValueBinding {
  ValueId value;
  LoomText type;
};

struct LoopArgument {
  ValueId value;
  ValueId initial;
  LoomText type;
  bool carried = true;
};

struct IfRegion;
struct ForRegion;
struct WhileRegion;

class LoomBlock {
public:
  void Emit(LoomText instruction);
  void Emit(IfRegion region);
  void Emit(ForRegion region);
  void Emit(WhileRegion region);
  void Append(LoomBlock block);

  void Write(std::string &out, size_t depth,
             const std::vector<std::string> &value_names,
             const ValueAliases &values, const SymbolAliases &symbols) const;
  LoomBlock Relocated(const SymbolAliases &symbols) const;

private:
  using Entry = std::variant<LoomText, std::shared_ptr<const IfRegion>,
                             std::shared_ptr<const ForRegion>,
                             std::shared_ptr<const WhileRegion>>;
  std::vector<Entry> entries_;
};

struct IfRegion {
  ValueId condition;
  std::vector<ValueBinding> results;
  LoomBlock body;
  std::optional<LoomBlock> otherwise;
};

struct ForRegion {
  ValueId index, begin, end, step;
  std::vector<LoopArgument> arguments;
  std::vector<ValueBinding> results;
  LoomBlock body;
};

struct WhileRegion {
  std::vector<LoopArgument> arguments;
  std::vector<ValueBinding> results;
  LoomBlock before;
  LoomBlock after;
};

struct FunctionSignature {
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<std::string> argument_names = {};
  std::string import_module = {};
  bool explicit_results = true;
};

class FunctionBuilder {
public:
  explicit FunctionBuilder(SymbolRef name, std::string attributes = {});

  ValueId NewValue();
  ValueId AddArgument(std::string name, LoomText type);
  ValueId AddArgument(LoomText type);
  void SetResults(std::vector<LoomText> results);
  LoomBlock &Prelude() { return prelude_; }
  LoomBlock &Body() { return body_; }
  const SymbolRef &Name() const { return name_; }

  void Write(std::string &out, const SymbolAliases &symbols = {}) const;
  FunctionBuilder Relocated(const SymbolAliases &symbols) const;

private:
  SymbolRef name_;
  std::string attributes_;
  size_t next_local_ = 0;
  std::vector<std::string> value_names_;
  std::vector<ValueBinding> arguments_;
  std::vector<LoomText> results_;
  LoomBlock prelude_;
  LoomBlock body_;
};

struct LoomLiteral {
  SymbolRef symbol;
  std::string bytes;
};

struct LoomMacroGroup {
  std::string canonical_prefix;
  std::string prefix;
  std::string capture_identity;
  std::string canonical_body;
  std::vector<std::string> symbols;
  std::shared_ptr<const class LoomModuleBuilder> body;
};

// This builder owns generated definitions. Raw input is limited to existing
// server emitters or wrappers and retains ownership of its own definitions.
// A failed builder retains the first diagnostic and cannot be published.
class LoomModuleBuilder {
public:
  SymbolRef InternLiteral(std::string_view bytes, std::string suggested_name);
  void Declare(SymbolRef symbol, const FunctionSignature &signature);
  void Define(FunctionBuilder function);
  void DefineOpaque(SymbolRef symbol, LoomText definition);
  void DefineOpaque(LoomText definitions, std::vector<std::string> symbols);
  void DefineMacros(std::string canonical_prefix, std::string prefix,
                    std::string capture_identity, LoomModuleBuilder body);
  void AppendRaw(std::string_view source);
  LoomModuleBuilder WithSymbolSuffix(std::string_view suffix) const;
  void Merge(const LoomModuleBuilder &other);

  std::string_view LiteralBytes(const SymbolRef &symbol) const;
  const std::vector<LoomLiteral> &Literals() const { return literals_; }
  const std::vector<LoomMacroGroup> &MacroGroups() const { return macros_; }
  const std::string &Error() const { return error_; }
  bool ContainsRawSource() const { return contains_raw_source_; }
  std::string Source() const;
  std::optional<std::string_view> AppendedSource(std::string_view source) const;
  static std::string LiteralDeclaration(const LoomLiteral &literal);

private:
  struct Declaration {
    SymbolRef symbol;
    LoomText spelling;
  };
  struct Opaque {
    LoomText source;
    std::vector<std::string> definitions;
  };
  struct LiteralIndex {
    size_t index;
  };
  struct MacroIndex {
    size_t index;
  };
  using Entry = std::variant<Declaration, FunctionBuilder, Opaque, LiteralIndex,
                             MacroIndex>;

  void Fail(std::string message);
  void AddDeclaration(Declaration declaration);
  void AddOpaque(Opaque opaque);
  void AddMacros(LoomMacroGroup macros);
  void AddLiteral(LoomLiteral literal);
  bool ReserveDefinition(const std::string &name);
  void CollectLiteralAliases(std::map<std::string_view, std::string> &canonical,
                             SymbolAliases &duplicates,
                             const SymbolAliases &symbols) const;
  void Write(std::string &out, const SymbolAliases &symbols,
             const SymbolAliases &duplicates) const;

  std::vector<Entry> entries_;
  std::vector<LoomLiteral> literals_;
  std::vector<LoomMacroGroup> macros_;
  std::map<std::string, std::string> declarations_;
  std::map<std::string, size_t> literal_bytes_;
  std::map<std::string, std::string> literal_symbols_;
  std::set<std::string> definitions_;
  std::map<std::pair<std::string, std::string>, size_t> macro_keys_;
  std::string error_;
  bool contains_raw_source_ = false;
};

} // namespace hrx::jinja::internal

#endif
