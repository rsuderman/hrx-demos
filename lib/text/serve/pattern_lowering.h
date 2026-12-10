// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_PATTERN_LOWERING_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_PATTERN_LOWERING_H_
#include "lib/text/analysis/format_analysis.h"
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>
namespace hrx::text::serve::internal {
class RecipeBuilder {
public:
  RecipeBuilder(const analysis::TextFormatAnalysis &analysis,
                std::string_view source);
  bool Build(const analysis::TextFormatAlternative &format,
             jinja::Template *out, std::string *error);
  bool BuildContinuation(const analysis::TextUserContinuation &continuation,
                         jinja::Template *out, std::string *error);
  bool BuildTurn(const std::vector<analysis::TextFormatPart> &parts,
                 const std::vector<analysis::TextFormatPart> &first_call_prefix,
                 jinja::Template *out, std::string *error,
                 std::string_view last_call_suffix = {});
  bool BuildCall(const std::vector<analysis::TextFormatPart> &parts,
                 jinja::Template *out, std::string *error);
  const std::string &assistant_binding() const { return assistant_; }
  const std::string &formatted_tools_binding() const {
    return formatted_tools_;
  }
  const std::string &ordinal_binding() const { return ordinal_; }

private:
  struct Context {
    std::string call;
    std::string key;
    std::string value;
    bool loop = false;
  };
  bool RetainMacroDeclarations(jinja::Template *out, std::string *error);
  std::string Fresh(const char *suffix);
  bool Semantic(analysis::TextCapture capture, const Context &context,
                jinja::Expr *out);
  void Bind(const Context &context, std::vector<jinja::Node> *out);
  bool Parts(const std::vector<analysis::TextFormatPart> &parts,
             const Context &context, std::vector<jinja::Node> *out,
             std::string *error);
  const std::map<std::string, analysis::TextCapture> &Bindings() const;
  const analysis::TextFormatAnalysis &analysis_;
  const analysis::TextUserContinuation *continuation_ = nullptr;
  bool turn_ = false;
  bool native_call_ = false;
  const std::vector<analysis::TextFormatPart> *first_call_prefix_ = nullptr;
  std::string_view last_call_suffix_;
  std::string_view source_;
  std::string assistant_;
  std::string formatted_tools_;
  std::string ordinal_;
  std::set<std::string> names_;
};
} // namespace hrx::text::serve::internal
#endif
