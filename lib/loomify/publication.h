// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_PUBLICATION_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_PUBLICATION_H_
#include <cstddef>
#include <cstdio>
#include <optional>
#include <string_view>
#include <cstdint>
#include <string>
#include <vector>
namespace hrx::model {
struct TextMetadata;
}
namespace hrx::loomify_gguf {
// Fixed numerical publication slots, independent of source marker spelling.
enum class PublicationLayout {
  kUnspecified = 0,
  kThreeStops,
  kTextAndTurn,
  kEosAndTurn,
  kHostManaged,
  kEos,
};
struct TokenIdentity {
  int32_t id = 0;
  std::string piece;
};
// Source-only raw stop identities consumed by the numerical publication.
struct PublicationTokenFacts {
  std::vector<TokenIdentity> raw_stops;
  size_t terminal_index = 0;
  std::string configuration_source;
  // Effective set is independent of legacy slots; exclusions are not re-added.
  std::vector<TokenIdentity> effective_stops;
  std::string effective_source;
  std::optional<TokenIdentity> canonical_terminal;
};
// Called once during Open with the same immutable catalog FILE. An unsupported
// template or external tokenizer cannot affect this source-only operation.
// Failure preserves output; Qwen35 succeeds with an empty optional result.
bool DerivePublicationTokenFacts(FILE *, std::string_view family,
                                 const model::TextMetadata &,
                                 std::optional<PublicationTokenFacts> *out,
                                 std::string *error);
} // namespace hrx::loomify_gguf
#endif
