// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_CONTROL_MODULE_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_CONTROL_MODULE_H_

#include "lib/jinja/compiler.h"
#include "lib/jinja/loom_builder.h"

#include <initializer_list>
#include <string>
#include <vector>
#include <string_view>
#include <utility>

namespace hrx::text::serve::internal {

// Serve supplies each hook's operations. The module owns definitions,
// declarations and the literal pool, and resolves its logical literal names
// before publishing the generated product.
class ControlModule {
public:
  void Literal(std::string name, std::string_view bytes) {
    const auto symbol = module_.InternLiteral(bytes, name);
    if (name != symbol.name)
      aliases_.emplace(std::move(name), symbol.name);
  }

  void Declare(jinja::internal::SymbolRef name,
               const jinja::internal::FunctionSignature &signature) {
    module_.Declare(std::move(name), signature);
  }

  void Own(std::string symbol) { definitions_.push_back(std::move(symbol)); }

  jinja::internal::LoomText
  Functions(std::initializer_list<std::string_view> definitions,
            jinja::internal::LoomText functions) {
    for (const auto name : definitions)
      Own(std::string(name));
    return functions;
  }

  bool Publish(jinja::GeneratedTemplate &product,
               jinja::Diagnostic *diagnostic) {
    module_.DefineOpaque(body.Relocated(aliases_), std::move(definitions_));
    return jinja::internal::SetGeneratedModule(std::move(module_), product,
                                               diagnostic);
  }

  jinja::internal::LoomText body;

private:
  jinja::internal::LoomModuleBuilder module_;
  jinja::internal::SymbolAliases aliases_;
  std::vector<std::string> definitions_;
};

} // namespace hrx::text::serve::internal
#endif // HRX_SOLUTIONS_LIB_TEXT_SERVE_CONTROL_MODULE_H_
