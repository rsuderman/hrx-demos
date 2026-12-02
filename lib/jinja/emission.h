// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_EMISSION_H_
#define HRX_SOLUTIONS_LIB_JINJA_EMISSION_H_

#include <algorithm>
#include <map>
#include <string>
#include <string_view>

namespace hrx::jinja::internal {

inline bool IsOwnedSymbolCharacter(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '$' || c >= 128;
}

// Advance over opaque quoted/comment bytes, including unterminated EOF spans.
// Matching declarations or symbols remains the caller's responsibility.
inline bool SkipOwnedOpaqueSpan(std::string_view source, size_t *cursor) {
  auto &i = *cursor;
  if (i >= source.size())
    return false;
  if (source[i] == '\"' || source[i] == '\'') {
    const auto quote = source[i++];
    while (i < source.size()) {
      const auto c = source[i++];
      if (c == '\\' && i < source.size())
        ++i;
      else if (c == quote)
        break;
    }
  } else if (source.substr(i, 2) == "//") {
    while (i < source.size() && source[i] != '\n')
      ++i;
  } else if (source.substr(i, 2) == "/*") {
    i += 2;
    while (i < source.size() && source.substr(i, 2) != "*/")
      ++i;
    i = std::min(i + 2, source.size());
  } else {
    return false;
  }
  return true;
}

// Substitute only explicitly owned symbol tokens, never bytes in string
// literals or comments. This is private-name relocation, not Loom parsing.
inline std::string
RewriteSymbols(std::string_view source,
               const std::map<std::string, std::string> &renames, char sigil) {
  std::string result;
  for (size_t i = 0; i < source.size();) {
    const auto begin = i;
    if (SkipOwnedOpaqueSpan(source, &i)) {
      result.append(source.substr(begin, i - begin));
      continue;
    }
    if (source[i] == sigil) {
      ++i;
      while (i < source.size()) {
        const auto c = static_cast<unsigned char>(source[i]);
        if (!IsOwnedSymbolCharacter(c))
          break;
        ++i;
      }
      const auto found =
          renames.find(std::string(source.substr(begin + 1, i - begin - 1)));
      if (found != renames.end()) {
        result += sigil + found->second;
        continue;
      }
    } else {
      ++i;
    }
    result.append(source.substr(begin, i - begin));
  }
  return result;
}

inline std::string HexBytes(std::string_view bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(bytes.size() * 2);
  for (unsigned char byte : bytes) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}

inline void AppendBufferLiteral(std::string_view name, std::string_view bytes,
                                std::string *out) {
  *out += "global.rodata.def @" + std::string(name) + " = bytes(\"" +
          HexBytes(bytes) + "\")\n";
}

// JSON escaping and Loom byte encoding are separate operations: UTF-8 bytes
// remain unchanged in JSON, then the complete JSON document becomes rodata.
inline std::string QuoteJsonString(std::string_view text,
                                   bool short_controls = false) {
  constexpr char digits[] = "0123456789abcdef";
  // Backspace through carriage return, with no short escape for vertical tab.
  constexpr char controls[] = "btn\0fr";
  std::string result = "\"";
  for (unsigned char byte : text) {
    if (byte == '"' || byte == '\\') {
      result += '\\';
      result += static_cast<char>(byte);
    } else if (byte < 32) {
      const char escaped =
          short_controls && byte >= 8 && byte <= 13 ? controls[byte - 8] : 0;
      if (escaped) {
        result += '\\';
        result += escaped;
      } else {
        result += "\\u00";
        result += digits[byte >> 4];
        result += digits[byte & 15];
      }
    } else {
      result += static_cast<char>(byte);
    }
  }
  return result + '"';
}

} // namespace hrx::jinja::internal

#endif
