// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/publication_internal.h"
#include "lib/loomify/architectures.h"
#include "lib/loomify/token_conventions.h"
#include "tools/model/architecture_spec.h"
#include <limits>
#include <utility>
namespace hrx::loomify_gguf::internal {
namespace {
bool Fail(std::string *error, std::string message) {
  if (error)
    *error = std::move(message);
  return false;
}
bool EmitSlotConfiguration(PublicationLayout layout, std::string_view prefix,
                           PublicationTokenFacts *facts, std::string *error) {
  std::vector<std::string_view> keys;
  switch (layout) {
  case PublicationLayout::kEos:
    keys = {"eos_id"};
    break;
  case PublicationLayout::kThreeStops:
    keys = {"end_text_id", "end_message_id", "end_turn_id"};
    break;
  case PublicationLayout::kTextAndTurn:
    keys = {"end_text_id", "end_turn_id"};
    break;
  case PublicationLayout::kEosAndTurn:
    keys = {"eos_id", "end_turn_id"};
    break;
  default:
    return Fail(error, "unsupported numerical publication layout");
  }
  if (facts->raw_stops.size() != keys.size() ||
      facts->terminal_index >= facts->raw_stops.size())
    return Fail(error,
                "source publication profile does not fit numerical slots");
  for (size_t i = 0; i < keys.size(); ++i)
    facts->configuration_source +=
        "config.def @" + std::string(prefix) + ".publication." +
        std::string(keys[i]) + " = " + std::to_string(facts->raw_stops[i].id) +
        " : i32\n";
  return true;
}
} // namespace
PublicationLayout SpecPublicationLayout(std::string_view family) {
  const auto *spec = model::FindArchitectureSpec(family);
  if (spec && spec->publication == model::SourcePublication::kHostManaged)
    return PublicationLayout::kHostManaged;
  if (spec && spec->publication == model::SourcePublication::kEosAndTurn)
    return PublicationLayout::kEosAndTurn;
  if (spec && spec->publication == model::SourcePublication::kThreeStops)
    return PublicationLayout::kThreeStops;
  return spec && spec->publication == model::SourcePublication::kEos
             ? PublicationLayout::kEos
             : PublicationLayout::kTextAndTurn;
}
const model::DeclaredToken *DeclaredRole(const model::TextMetadata &text,
                                         std::string_view key) {
  for (const auto &token : text.tokens)
    if (token.source_key == key)
      return &token;
  return nullptr;
}
bool ReadTokenIdentity(const model::TextMetadata &text,
                       const model::DeclaredToken &role, TokenIdentity *out,
                       std::string *error) {
  auto piece = text.token_pieces.find(role.id);
  if (role.id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
      piece == text.token_pieces.end() || piece->second.empty())
    return Fail(error, "invalid token identity for " + role.source_key);
  *out = {static_cast<int32_t>(role.id), piece->second};
  return true;
}
bool DeriveSourcePublication(FILE *file, PublicationLayout layout,
                             std::string_view config_prefix,
                             const model::TextMetadata &text,
                             std::optional<PublicationTokenFacts> *out,
                             std::string *error) {
  if (!out)
    return Fail(error, "publication token output is required");
  switch (layout) {
  case PublicationLayout::kHostManaged:
    *out = std::nullopt;
    if (error)
      error->clear();
    return true;
  case PublicationLayout::kThreeStops:
  case PublicationLayout::kTextAndTurn:
  case PublicationLayout::kEosAndTurn:
  case PublicationLayout::kEos:
    break;
  default:
    return Fail(error, "unsupported numerical publication layout");
  }
  if (!file || !text.vocabulary)
    return Fail(error, "publication requires GGUF vocabulary");
  PublicationTokenFacts facts;
  const auto *architecture = SelectArchitecture(config_prefix);
  const bool has_canonical_pool =
      architecture && architecture->runtime_pool_keys.size() == 1 &&
      std::string_view(architecture->runtime_pool_keys.front()) ==
          "loomify.attention.pool_capacity";
  if (!ResolvePublicationConventions(file, layout, text, &facts, error) ||
      (!has_canonical_pool &&
       !EmitSlotConfiguration(layout, config_prefix, &facts, error)))
    return false;
  const auto *spec = model::FindArchitectureSpec(config_prefix);
  if (spec && spec->raw_publication) {
    if (facts.raw_stops.empty() || facts.raw_stops.size() > 2)
      return Fail(error,
                  "guarded source publication requires one or two raw stops");
    facts.configuration_source =
        "config.def @loomify.publication.raw_count = " +
        std::to_string(facts.raw_stops.size()) + " : index\n" +
        "config.def @loomify.publication.raw_first = " +
        std::to_string(facts.raw_stops[0].id) + " : i32\n" +
        "config.def @loomify.publication.raw_second = " +
        std::to_string(facts.raw_stops.size() == 2 ? facts.raw_stops[1].id
                                                   : 0) +
        " : i32\n";
  }
  facts.effective_source = EmitTokenConventionSource(
      facts.effective_stops, facts.canonical_terminal->id);
  *out = std::move(facts);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loomify_gguf::internal

namespace hrx::loomify_gguf {
bool DerivePublicationTokenFacts(FILE *file, std::string_view family,
                                 const model::TextMetadata &text,
                                 std::optional<PublicationTokenFacts> *out,
                                 std::string *error) {
  if (!out) {
    if (error)
      *error = "publication token output is required";
    return false;
  }
  const auto *architecture = SelectArchitecture(family);
  if (!architecture) {
    if (error)
      *error = "unsupported publication token provider";
    return false;
  }
  return internal::DeriveSourcePublication(
      file, architecture->publication_layout, architecture->family, text, out,
      error);
}
} // namespace hrx::loomify_gguf
