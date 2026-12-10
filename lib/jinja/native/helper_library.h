// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_NATIVE_HELPER_LIBRARY_H_
#define HRX_SOLUTIONS_LIB_JINJA_NATIVE_HELPER_LIBRARY_H_

#include "lib/jinja/compiler.h"

#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::jinja::internal {

// Bundled bytes are a closed helper world. A caller may use the same resource
// names for completely different providers and still use direct preparation.
std::string_view BundledHelperDigest(std::string_view resource);
bool MatchesBundledHelper(std::string_view bytes, std::string_view digest);
bool PrepareHelperForwarders(std::string_view source, std::string *transformed,
                             std::vector<std::string> *exports,
                             std::set<std::string> *symbols,
                             std::set<std::string> *dependencies);
bool CanUseHelperLibrary(const GeneratedTemplate &generated,
                         const std::vector<std::string> &roots,
                         const std::set<std::string> &helper_symbols);

} // namespace hrx::jinja::internal

#endif // HRX_SOLUTIONS_LIB_JINJA_NATIVE_HELPER_LIBRARY_H_
