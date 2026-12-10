// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/native/helper_library.h"

#include "lib/jinja/loom_builder.h"
#include "loom/util/digest.h"

#include <utility>

namespace hrx::jinja::internal {
namespace {

constexpr std::pair<std::string_view, std::string_view> kBundledHelpers[] = {
#include "lib/jinja/native/bundled_helper_digests.inc"
};

constexpr std::string_view kImportPrefix = "__jinja_rt.";

bool StartsWith(std::string_view text, std::string_view prefix) {
  return text.substr(0, prefix.size()) == prefix;
}

std::string_view Trim(std::string_view text) {
  constexpr std::string_view whitespace = " \t\r\n";
  const auto first = text.find_first_not_of(whitespace);
  if (first == std::string_view::npos)
    return {};
  return text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

std::string_view Symbol(std::string_view line) {
  const auto begin = line.find('@');
  if (begin == std::string_view::npos)
    return {};
  const auto tail = line.substr(begin + 1);
  return tail.substr(0, tail.find_first_of(" (\t=\r\n"));
}

bool SupportedType(std::string_view type) {
  return type == "buffer" || type == "offset" || type == "index" ||
         type == "i1" || type == "i32" || type == "i64" || type == "f64";
}

void AppendDelimited(std::string *text, std::string_view item) {
  if (!text->empty())
    *text += ", ";
  *text += item;
}

// Read the finite one-line helper ABI used by the verified bundled sources.
// Reject any new declaration shape before selecting a helper VM library.
bool BuildForwarder(std::string_view header, std::string_view name,
                    std::string *out) {
  const auto begin = header.find('(', header.find('@'));
  const auto end = header.find(')', begin);
  if (begin == std::string_view::npos || end == std::string_view::npos)
    return false;
  const auto args = header.substr(begin + 1, end - begin - 1);
  const auto types = [&](std::string_view list, bool parameters,
                         std::string *type_list, std::string *operands) {
    while (!Trim(list).empty()) {
      const auto comma = list.find(',');
      auto field = Trim(list.substr(0, comma));
      if (parameters) {
        const auto colon = field.find(':');
        if (!StartsWith(field, "%") || colon == std::string_view::npos)
          return false;
        AppendDelimited(operands, Trim(field.substr(0, colon)));
        field = Trim(field.substr(colon + 1));
      }
      if (!SupportedType(field))
        return false;
      AppendDelimited(type_list, field);
      if (comma == std::string_view::npos)
        break;
      list.remove_prefix(comma + 1);
    }
    return true;
  };
  auto returns = Trim(header.substr(end + 1));
  std::string arguments, input_types, output_types, results;
  if (!types(args, true, &input_types, &arguments))
    return false;
  if (returns.empty() || returns.back() != '{')
    return false;
  returns = Trim(returns.substr(0, returns.size() - 1));
  if (!returns.empty()) {
    if (!StartsWith(returns, "-> (") || returns.back() != ')')
      return false;
    if (!types(returns.substr(4, returns.size() - 5), false, &output_types,
               nullptr))
      return false;
    if (args.find("%__jinja_rt_result") != std::string_view::npos)
      return false;
    size_t ordinal = 0;
    for (char byte : output_types)
      if (byte == ',')
        AppendDelimited(&results,
                        "%__jinja_rt_result" + std::to_string(ordinal++));
    if (!output_types.empty())
      AppendDelimited(&results, "%__jinja_rt_result" + std::to_string(ordinal));
  }

  const std::string alias = std::string(kImportPrefix) + std::string(name);
  const std::string parameters = "(" + std::string(args) + ")";
  *out += "func.decl import(\"jinja_rt\", \"" + std::string(name) + "\") @" +
          alias + parameters;
  if (!output_types.empty())
    *out += " -> (" + output_types + ")";
  *out += "\nfunc.def public inline @" + std::string(name) + parameters;
  if (!output_types.empty())
    *out += " -> (" + output_types + ")";
  *out += " {\n  ";
  if (!results.empty())
    *out += results + " = ";
  *out += "func.call @" + alias + "(" + arguments + ") : (" + input_types + ")";
  if (!output_types.empty())
    *out += " -> (" + output_types + ")";
  *out += "\n  func.return";
  if (!results.empty())
    *out += " " + results + " : " + output_types;
  *out += "\n}\n";
  return true;
}
} // namespace

std::string_view BundledHelperDigest(std::string_view resource) {
  for (const auto &[name, digest] : kBundledHelpers)
    if (resource == name)
      return digest;
  return {};
}

bool MatchesBundledHelper(std::string_view bytes, std::string_view expected) {
  constexpr std::string_view hex = "0123456789abcdef";
  loom_sha256_t digest;
  if (expected.size() != 2 * sizeof(digest.bytes))
    return false;
  loom_sha256_compute(iree_make_const_byte_span(bytes.data(), bytes.size()),
                      &digest);
  for (size_t i = 0; i < sizeof(digest.bytes); ++i)
    if (expected[2 * i] != hex[digest.bytes[i] >> 4] ||
        expected[2 * i + 1] != hex[digest.bytes[i] & 15])
      return false;
  return true;
}

bool PrepareHelperForwarders(std::string_view source, std::string *transformed,
                             std::vector<std::string> *exports,
                             std::set<std::string> *symbols,
                             std::set<std::string> *dependencies) {
  constexpr std::string_view public_function = "func.def public ";
  for (size_t next_line; !source.empty(); source.remove_prefix(next_line)) {
    const size_t newline = source.find('\n');
    next_line = newline == std::string_view::npos ? source.size() : newline + 1;
    const auto line = source.substr(0, next_line);
    if (StartsWith(line, "func.decl @"))
      dependencies->emplace(Symbol(line));
    if (StartsWith(line, "func.def ") ||
        StartsWith(line, "global.rodata.def ") ||
        StartsWith(line, "global.constant ")) {
      if (!symbols->emplace(Symbol(line)).second)
        return false;
    } else if (StartsWith(line, "global.")) {
      // Shared helpers may only hold immutable globals.
      return false;
    }
    if (!StartsWith(line, public_function) ||
        StartsWith(line.substr(public_function.size()), "inline ")) {
      transformed->append(line);
      continue;
    }
    const auto symbol = Symbol(line);
    // Bodies of the bundled top-level functions close at the left margin.
    const auto close = source.find("\n}\n", next_line - 1);
    if (symbol.empty() || close == std::string_view::npos ||
        !BuildForwarder(Trim(line), symbol, transformed))
      return false;
    exports->emplace_back(symbol);
    next_line = close + 3;
  }
  return true;
}

bool CanUseHelperLibrary(const GeneratedTemplate &generated,
                         const std::vector<std::string> &roots,
                         const std::set<std::string> &helper_symbols) {
  if (!generated.module || generated.module->ContainsRawSource())
    return false;
  const auto suffix = generated.module->AppendedSource(generated.source);
  if (!suffix || !suffix->empty())
    return false;
  for (const auto &root : roots)
    if (helper_symbols.count(root))
      return false;
  std::string_view source = generated.source;
  if (source.find(kImportPrefix) != std::string_view::npos ||
      source.find("\"jinja_rt\"") != std::string_view::npos)
    return false;
  for (size_t next_line; !source.empty(); source.remove_prefix(next_line)) {
    const size_t newline = source.find('\n');
    next_line = newline == std::string_view::npos ? source.size() : newline + 1;
    const auto line = Trim(source.substr(0, next_line));
    if ((StartsWith(line, "func.def ") || StartsWith(line, "global.")) &&
        helper_symbols.count(std::string(Symbol(line))))
      return false;
  }
  return true;
}

} // namespace hrx::jinja::internal
