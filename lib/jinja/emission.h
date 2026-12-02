// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_EMISSION_H_
#define HRX_SOLUTIONS_LIB_JINJA_EMISSION_H_

#include <string>
#include <string_view>

namespace hrx::jinja::internal {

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
