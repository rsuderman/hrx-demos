// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/tokenizer_materialization.h"
#include "iree/base/internal/json.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/vocab/vocab.h"
#include <map>
#include <memory>
#include <set>
namespace hrx::loomify_gguf {
namespace {
using View = iree_string_view_t;
View V(std::string_view s) { return iree_make_string_view(s.data(), s.size()); }
std::string S(View s) { return {s.data, s.size}; }
bool Ok(iree_status_t status, std::string *error) {
  if (iree_status_is_ok(status))
    return true;
  char message[2048] = {};
  iree_host_size_t length = 0;
  iree_status_format(status, sizeof(message), message, &length);
  if (error)
    *error = message;
  iree_status_ignore(status);
  return false;
}
iree_status_t Invalid(const char *text) {
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", text);
}
std::string Quote(std::string_view text) {
  const char hex[] = "0123456789abcdef";
  std::string s = "\"";
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') {
      s += '\\';
      s += char(c);
    } else if (c < 32) {
      s += "\\u00";
      s += hex[c >> 4];
      s += hex[c & 15];
    } else
      s += char(c);
  }
  return s + '"';
}
struct Fields {
  std::map<std::string, View> values;
};
iree_status_t Field(void *opaque, View key, View value) {
  std::string decoded(key.size, '\0');
  iree_host_size_t size = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(key, decoded.size(), decoded.data(), &size));
  decoded.resize(size);
  if (!static_cast<Fields *>(opaque)->values.emplace(decoded, value).second)
    return Invalid("duplicate tokenizer JSON key");
  return iree_ok_status();
}
// An empty Sequence has the same matching semantics as a null normalizer.
bool HasIdentityNormalizer(View value) {
  value = iree_string_view_trim(value);
  if (iree_string_view_equal(value, IREE_SV("null")))
    return true;
  if (!value.size || value.data[0] != '{')
    return false;
  Fields fields;
  if (!Ok(iree_json_enumerate_object(value, Field, &fields), nullptr))
    return false;
  const auto type = fields.values.find("type");
  const auto list = fields.values.find("normalizers");
  if (type == fields.values.end() || list == fields.values.end())
    return false;
  char name[8];
  iree_host_size_t size = 0;
  if (!Ok(iree_json_lookup_string(
              value, IREE_SV("type"),
              iree_make_mutable_string_view(name, sizeof(name)), &size),
          nullptr) ||
      !iree_string_view_equal(iree_make_string_view(name, size),
                              IREE_SV("Sequence")))
    return false;
  const auto items = iree_string_view_trim(list->second);
  return items.size >= 2 && items.data[0] == '[' &&
         items.data[items.size - 1] == ']' &&
         !iree_string_view_trim(
              iree_make_string_view(items.data + 1, items.size - 2))
              .size;
}
struct Rows {
  const std::map<int32_t, const TokenRepair *> *repairs;
  std::set<int64_t> ids;
  std::set<std::string> pieces;
  std::set<int32_t> applied;
  std::vector<std::string> result;
  bool changed = false;
  bool identity_normalizer = false;
};
iree_status_t Row(void *opaque, iree_host_size_t, View value) {
  auto &rows = *static_cast<Rows *>(opaque);
  Fields fields;
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object(value, Field, &fields));
  int64_t id = -1;
  IREE_RETURN_IF_ERROR(
      iree_json_try_lookup_int64(value, IREE_SV("id"), -1, &id));
  std::string content(value.size, '\0');
  iree_host_size_t size = 0;
  IREE_RETURN_IF_ERROR(iree_json_lookup_string(
      value, IREE_SV("content"),
      iree_make_mutable_string_view(content.data(), content.size()), &size));
  content.resize(size);
  if (!rows.ids.insert(id).second || !rows.pieces.insert(content).second)
    return Invalid("duplicate added-token identity");
  std::string result = S(value);
  auto repair = id >= 0 && id <= INT32_MAX ? rows.repairs->find(int32_t(id))
                                           : rows.repairs->end();
  if (repair != rows.repairs->end()) {
    const auto &r = *repair->second;
    if (r.token.piece != content)
      return Invalid("added-token identity disagrees with convention");
    for (const char *flag : {"normalized", "lstrip", "rstrip", "single_word"}) {
      bool set = false;
      IREE_RETURN_IF_ERROR(
          iree_json_try_lookup_bool(value, V(flag), false, &set));
      // With an identity normalizer, normalized matching is unchanged. Preserve
      // the source flag; all boundary-sensitive matching remains unsupported.
      if (set &&
          !(std::string_view(flag) == "normalized" && rows.identity_normalizer))
        return Invalid(
            "token convention requires exact unnormalized added-token matching");
    }
    bool special = false;
    IREE_RETURN_IF_ERROR(
        iree_json_try_lookup_bool(value, IREE_SV("special"), false, &special));
    if (special != r.special) {
      const std::string replacement = r.special ? "true" : "false";
      auto at = fields.values.find("special");
      if (at != fields.values.end())
        result.replace(size_t(at->second.data - value.data), at->second.size,
                       replacement);
      else
        result.insert(result.rfind('}'), ",\"special\":" + replacement);
      rows.changed = true;
    }
    rows.applied.insert(r.token.id);
  }
  rows.result.push_back(std::move(result));
  return iree_ok_status();
}
} // namespace
bool MaterializeTokenizer(std::string_view original, const TokenConventions &c,
                          std::string *derived, std::string *error) {
  if (!derived) {
    if (error)
      *error = "tokenizer output required";
    return false;
  }
  Fields root;
  if (!Ok(iree_json_enumerate_object(V(original), Field, &root), error))
    return false;
  std::string compatible;
  if (const auto at = root.values.find("normalizer"); at != root.values.end()) {
    Fields normalizer;
    const auto value = at->second;
    if (Ok(iree_json_enumerate_object(value, Field, &normalizer), nullptr) &&
        normalizer.values.size() == 1 && normalizer.values.count("type") &&
        iree_string_view_equal(normalizer.values.at("type"), IREE_SV("NFKC"))) {
      // Compatibility decomposition followed by canonical composition is
      // NFKC. Keep the stock file and derive the native representation.
      compatible = original;
      compatible.replace(
          size_t(value.data - original.data()), value.size,
          R"({"type":"Sequence","normalizers":[{"type":"NFKD"},{"type":"NFC"}]})");
      original = compatible;
      root.values.clear();
      if (!Ok(iree_json_enumerate_object(V(original), Field, &root), error))
        return false;
    }
  }
  iree_tokenizer_t *raw = nullptr;
  if (!Ok(iree_tokenizer_from_huggingface_json(V(original),
                                               iree_allocator_system(), &raw),
          error))
    return false;
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  const auto *vocab = iree_tokenizer_vocab(raw);
  std::map<int32_t, const TokenRepair *> repairs;
  std::set<int32_t> seen_repairs;
  for (const auto &repair : c.repairs) {
    if (repair.token.id < 0 || !seen_repairs.insert(repair.token.id).second) {
      if (error)
        *error = "invalid or duplicate convention repair identity";
      return false;
    }
    const auto native_id =
        iree_tokenizer_vocab_lookup(vocab, V(repair.token.piece));
    const auto native_piece =
        iree_tokenizer_vocab_token_text(vocab, repair.token.id);
    // GGUF model vocabularies can have unused padding beyond the HF tokenizer
    // capacity. Native decoding already drops those absent/gap IDs; do not add
    // fabricated HF vocabulary entries or hide a different existing token.
    if (repair.unused && native_id < 0 && native_piece.size == 0 &&
        (uint64_t(repair.token.id) >= iree_tokenizer_vocab_capacity(vocab) ||
         (iree_tokenizer_vocab_token_attrs(vocab, repair.token.id) &
          IREE_TOKENIZER_TOKEN_ATTR_UNUSED)))
      continue;
    if (iree_tokenizer_vocab_lookup(vocab, V(repair.token.piece)) !=
            repair.token.id ||
        !iree_string_view_equal(
            iree_tokenizer_vocab_token_text(vocab, repair.token.id),
            V(repair.token.piece)) ||
        !repairs.emplace(repair.token.id, &repair).second) {
      if (error)
        *error = "token convention " + repair.rule +
                 ": native ID/piece mismatch for " + repair.token.piece +
                 " at " + std::to_string(repair.token.id);
      return false;
    }
  }
  Rows rows{&repairs};
  const auto normalizer = root.values.find("normalizer");
  rows.identity_normalizer = normalizer == root.values.end() ||
                             HasIdentityNormalizer(normalizer->second);
  const auto added = root.values.find("added_tokens");
  if (added != root.values.end() &&
      !Ok(iree_json_enumerate_array(added->second, Row, &rows), error))
    return false;
  for (const auto &[id, repair] : repairs) {
    if (rows.applied.count(id))
      continue;
    if (rows.pieces.count(repair->token.piece)) {
      if (error)
        *error = "conflicting added token piece";
      return false;
    }
    rows.result.push_back(
        "{\"id\":" + std::to_string(id) +
        ",\"content\":" + Quote(repair->token.piece) +
        ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":" +
        (repair->special ? "true}" : "false}"));
    rows.changed = true;
  }
  std::string result;
  if (rows.changed) {
    std::string array = "[";
    for (size_t i = 0; i < rows.result.size(); ++i) {
      if (i)
        array += ',';
      array += rows.result[i];
    }
    array += ']';
    result = original;
    if (added != root.values.end())
      result.replace(size_t(added->second.data - original.data()),
                     added->second.size, array);
    else
      result.insert(result.rfind('}'), ",\"added_tokens\":" + array);
    iree_tokenizer_t *check = nullptr;
    if (!Ok(iree_tokenizer_from_huggingface_json(
                V(result), iree_allocator_system(), &check),
            error))
      return false;
    iree_tokenizer_free(check);
  }
  *derived = rows.changed ? std::move(result) : std::move(compatible);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf
