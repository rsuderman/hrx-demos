// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TOKEN_CONVENTIONS_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TOKEN_CONVENTIONS_H_
#include "lib/loomify/publication.h"
#include <map>
#include <optional>
namespace hrx::loomify_gguf {
// Finite audited catalog has fewer than 64 distinct stop spellings/roles.
inline constexpr size_t kTokenConventionStopCapacity = 64;
struct TokenRepair {
  TokenIdentity token;
  bool special = true;
  bool unused = false;
  std::string rule;
  int32_t raw_type = 1;
};
struct TokenConventions {
  std::map<std::string, TokenIdentity> roles;
  std::vector<TokenIdentity> stops;
  std::vector<TokenIdentity> removed_stops;
  std::vector<TokenRepair> repairs;
  std::vector<std::string> rules;
  std::map<std::string, TokenIdentity> raw_roles;
  std::optional<TokenIdentity> terminal;
};
// Source-only, bounded metadata reads; never depends on a chat template or an
// external tokenizer. Numeric IDs always come from the actual vocabulary.
bool ResolveTokenConventions(FILE *, const model::TextMetadata &,
                             TokenConventions *, std::string *);
bool ResolvePublicationConventions(FILE *, PublicationLayout,
                                   const model::TextMetadata &,
                                   PublicationTokenFacts *, std::string *);
bool ResolveCanonicalTerminal(const std::vector<TokenIdentity> &,
                              const TokenIdentity &preferred,
                              TokenIdentity *out, std::string *error);
std::string EmitTokenConventionSource(const std::vector<TokenIdentity> &,
                                      int32_t terminal = 0);
std::string TokenConventionProvenance(const TokenConventions &);
} // namespace hrx::loomify_gguf
#endif
