// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/prefill_audit.h"
#include "iree/base/tooling/flags.h"
#include "lib/loomify/chat_policy.h"
#include "lib/loomify/gguf_model_builder.h"
#include "lib/loomify/linking.h"
#include "lib/loomify/platforms.h"
#include "lib/text/serve/template_analysis.h"
#include "tools/model/text_metadata.h"
#include "loomc/target/amdgpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iomanip>
#include <sstream>
#include "loom/util/digest.h"
#include <memory>
#include <string>
#include <vector>

IREE_FLAG(
    string, platform, "auto",
    "Generation recipe: auto (default), amdgpu:gfx11-generic, or amdgpu:gfx1151.");
IREE_FLAG(string, gguf, nullptr,
          "Input GGUF checkpoint (weights remain external).");
IREE_FLAG_LIST_NAMED(
    string, gguf_part, "gguf-part",
    "Explicit additional split member, repeated in split.no order.");
IREE_FLAG(string, dflash, nullptr,
          "Optional immutable DFlash sidecar GGUF for a supported target.");
IREE_FLAG(string, output, nullptr,
          "New numerical .loombc or .loom output file.");
IREE_FLAG(string, format, "bc",
          "Module serialization: bc or loom; inspection is always text.");
IREE_FLAG_NAMED(
    string, output_dir, "output-dir", nullptr,
    "New directory for a complete Serve package (requires tokenizer).");
IREE_FLAG_NAMED(
    string, configuration_output, "configuration-output", nullptr,
    "New inspection directory: numeric.loom and optional serve-data.loom. "
    "Written before native export and retained if later native export fails.");
IREE_FLAG_NAMED(string, chat_template, "chat-template", nullptr,
                "Named GGUF chat template; requires tokenizer.");
IREE_FLAG_NAMED(string, chat_template_file, "chat-template-file", nullptr,
                "Explicit local Jinja template; requires tokenizer.");
IREE_FLAG(string, tokenizer, nullptr,
          "Matching external tokenizer.json for package data.");
IREE_FLAG_NAMED(
    bool, check_control, "check-control", false,
    "Check generated text/control independently of model architecture; "
    "requires tokenizer, produces no package.");
IREE_FLAG_NAMED(string, check_result, "check-result", nullptr,
                "New JSON file with a typed compilation outcome.");
IREE_FLAG_NAMED(int64_t, context_capacity, "context-capacity", 512,
                "Baked context capacity.");
IREE_FLAG_NAMED(
    int64_t, prefill_capacity, "prefill-capacity", 128,
    "Baked prefill chunk size (up to 2048 for Qwen4Exp, 512 otherwise).");

IREE_FLAG_NAMED(
    bool, strict_prefill_audit, "strict-prefill-audit", false,
    "Reject potential classified large-prefill fallbacks or incomplete audit; numerical export only.");

namespace {
namespace fs = std::filesystem;
using namespace hrx::loomify_gguf;
template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string outcome = "internal_error", diagnostic, effective_template = "null";
std::string prefill_audit = "null";
bool resources_unavailable = false, internal_error = false;
std::string Json(std::string_view text) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : text) {
    if (c == '"' || c == '\\')
      out << '\\' << char(c);
    else if (c < 32)
      out << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
          << unsigned(c);
    else
      out << char(c);
  }
  out << '"';
  return out.str();
}
std::string Digest(std::string_view text) {
  loom_sha256_state_t hash;
  loom_sha256_initialize(&hash);
  loom_sha256_update(&hash,
                     iree_make_const_byte_span(text.data(), text.size()));
  loom_sha256_t value;
  loom_sha256_finalize(&hash, &value);
  std::ostringstream out;
  for (unsigned char c : value.bytes)
    out << std::hex << std::setw(2) << std::setfill('0') << unsigned(c);
  return out.str();
}
int Error(const std::string &message) {
  diagnostic = message;
  std::fprintf(stderr, "loomify-gguf: %s\n", message.c_str());
  return 1;
}
bool Check(loomc_status_t status) {
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    const auto message = loomc_status_message(status);
    diagnostic.assign(message.data, message.size);
    std::fprintf(stderr, "loomify-gguf: %.*s\n", int(message.size),
                 message.data);
  }
  loomc_status_free(status);
  return ok;
}
fs::path LibraryRoot(const char *executable) {
  // Choose the conventional BUILD-owned resource root. Text-inclusive
  // configuration validates its helpers before inspection can be published.
  if (const auto *root = std::getenv("RUNFILES_DIR"))
    if (*root)
      return fs::path(root) / "_main";
  return fs::path(std::string(executable) + ".runfiles") / "_main";
}
bool CheckControl(const fs::path &library_root, std::string *error) {
  std::unique_ptr<FILE, decltype(&std::fclose)> file(
      std::fopen(FLAG_gguf, "rb"), std::fclose);
  outcome = "input_unavailable";
  if (!file || std::setvbuf(file.get(), nullptr, _IONBF, 0)) {
    *error = "cannot open unbuffered GGUF for text check";
    return false;
  }
  hrx::model::GgufCatalog catalog;
  hrx::model::TextMetadata metadata;
  ChatTemplateSelection selected;
  const auto name = FLAG_chat_template
                        ? std::optional<std::string>(FLAG_chat_template)
                        : std::nullopt;
  const auto template_file =
      FLAG_chat_template_file
          ? std::optional<std::string>(FLAG_chat_template_file)
          : std::nullopt;
  outcome = "compilation_failed";
  if (!hrx::model::ReadGgufCatalog(file.get(), &catalog, error) ||
      !hrx::model::ReadTextMetadata(file.get(), catalog, &metadata, error))
    return false;
  outcome = "input_unavailable";
  if (!SelectChatTemplateSource(metadata, name, &selected, error,
                                template_file))
    return false;
  if (selected.source_key.size() > 4096) {
    outcome = "internal_error";
    *error = "selected template identity exceeds report budget";
    return false;
  }
  effective_template = "{\"name\":" + Json(selected.source_key) +
                       ",\"sha256\":" + Json(Digest(selected.source_text)) +
                       "}";
  std::ifstream tokenizer(FLAG_tokenizer, std::ios::binary);
  if (!tokenizer) {
    *error = "cannot open tokenizer for text check";
    return false;
  }
  const std::string tokenizer_json((std::istreambuf_iterator<char>(tokenizer)),
                                   std::istreambuf_iterator<char>());
  if (tokenizer.bad()) {
    *error = "cannot read tokenizer for text check";
    return false;
  }
  std::error_code ec;
  const auto scratch = fs::temp_directory_path(ec);
  if (ec) {
    outcome = "internal_error";
    *error = "cannot resolve text-check scratch: " + ec.message();
    return false;
  }
  PreparedTextControl text;
  const hrx::text::serve::TemplateAnalysisOptions options{
      library_root.string(), scratch.string(), false, &resources_unavailable,
      &internal_error};
  outcome = "compilation_failed";
  // No model descriptor or architecture selection: text support can pass for a
  // model whose compute is not supported. Package cross-binding is separate.
  if (!PrepareGeneratedText(selected, file.get(), metadata, std::nullopt,
                            tokenizer_json, options, &text, error))
    return false;
  outcome = "internal_error";
  loomc_context_t *context = nullptr;
  if (!Check(
          loomc_context_create(nullptr, loomc_allocator_system(), &context))) {
    *error = "cannot create text-check compiler context";
    return false;
  }
  Owner<loomc_context_t, loomc_context_release> context_owner(
      context, loomc_context_release);
  loomc_workspace_t *workspace = nullptr;
  if (!Check(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                    &workspace))) {
    *error = "cannot create text-check compiler workspace";
    return false;
  }
  Owner<loomc_workspace_t, loomc_workspace_release> workspace_owner(
      workspace, loomc_workspace_release);
  std::vector<std::string> products;
  for (const auto &helper : text.helper_requirements)
    products.push_back((library_root / helper).string());
  std::vector<const char *> roots;
  for (const auto &root : text.roots)
    roots.push_back(root.c_str());
  loomc_module_t *module = nullptr;
  outcome = "compilation_failed";
  if (!LinkConfiguredProducts(context, workspace, text.source, products, roots,
                              false, &module, error, &resources_unavailable,
                              &internal_error))
    return false;
  Owner<loomc_module_t, loomc_module_release> module_owner(
      module, loomc_module_release);
  return true;
}
bool WriteText(const fs::path &path, const std::string &source) {
  std::ofstream file(path, std::ios::binary);
  file.write(source.data(), source.size());
  file.close();
  return bool(file);
}
bool Inspect(const fs::path &directory, const GgufConfiguration &configuration,
             std::string *error) {
  // create_directory acquires exclusive ownership; existing files/symlinks and
  // missing parents fail without taking ownership or deleting anything.
  std::error_code ec;
  if (!fs::create_directory(directory, ec) || ec) {
    *error =
        "cannot create new configuration directory: " + directory.string() +
        ": " + ec.message();
    return false;
  }
  if (WriteText(directory / "numeric.loom",
                configuration.configuration_source()) &&
      (!configuration.has_package_configuration() ||
       WriteText(directory / "serve-data.loom",
                 configuration.package_data_source())))
    return true;
  *error = "cannot write or close configuration output";
  fs::remove_all(directory, ec);
  if (ec)
    *error += "; cannot remove owned partial configuration: " + ec.message();
  return false;
}
bool SameDestination(const char *a, const char *b, std::string *error) {
  std::error_code ec;
  const auto first = fs::weakly_canonical(fs::absolute(a, ec), ec);
  if (ec) {
    *error = "cannot resolve output destination: " + ec.message();
    return true;
  }
  const auto second = fs::weakly_canonical(fs::absolute(b, ec), ec);
  if (ec) {
    *error = "cannot resolve output destination: " + ec.message();
    return true;
  }
  if (first == second) {
    *error = "inspection and native output destinations must be distinct";
    return true;
  }
  return false;
}
} // namespace

int Run(int argc, char **argv) {
  iree_flags_set_usage(
      "loomify-gguf",
      "Generate a supported complete model from GGUF using maintained Loom products.\n"
      "Platform recipe: --platform=auto (default) detects a live AMD GPU.\n"
      "For offline export, specify amdgpu:gfx11-generic or amdgpu:gfx1151.\n"
      "  --gguf=MODEL --output=NEW_FILE [--format=bc|loom]\n"
      "  --gguf=MODEL --tokenizer=JSON --output-dir=NEW_DIRECTORY\n"
      "  --gguf=MODEL --configuration-output=NEW_DIRECTORY [--tokenizer=JSON]\n"
      "  --gguf=MODEL --tokenizer=JSON --check-control\n"
      "Configuration inspection may accompany either export; numerical export rejects tokenizer/template flags.\n"
      "Numerical-only inspection needs no Loom products. Text-inclusive inspection compiles and validates text on CPU.\n"
      "Successful inspection is retained\n"
      "if a later native export fails. Existing output paths are never replaced.\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  const bool module = FLAG_output != nullptr,
             package = FLAG_output_dir != nullptr;
  const bool inspect = FLAG_configuration_output != nullptr,
             tokenizer = FLAG_tokenizer != nullptr;
  if (argc != 1 || !FLAG_gguf || !*FLAG_gguf)
    return Error("--gguf=PATH is required");
  for (const auto *path :
       {FLAG_output, FLAG_output_dir, FLAG_configuration_output, FLAG_tokenizer,
        FLAG_chat_template, FLAG_chat_template_file, FLAG_dflash})
    if (path && !*path)
      return Error("explicit paths/template names must not be empty");
  if (FLAG_chat_template && FLAG_chat_template_file)
    return Error("select --chat-template or --chat-template-file");
  if (FLAG_strict_prefill_audit &&
      (!module || package || inspect || FLAG_check_control))
    return Error("--strict-prefill-audit requires numerical-only --output");
  if (FLAG_check_control) {
    if (!tokenizer || module || package || inspect || FLAG_dflash)
      return Error("--check-control requires tokenizer and no output options");
    std::string error;
    return CheckControl(LibraryRoot(argv[0]), &error) ? 0 : Error(error);
  }
  if (FLAG_check_result && (!module || package || inspect))
    return Error("--check-result requires numerical export or --check-control");
  if ((!module && !package && !inspect) || (module && package))
    return Error(
        "select --output, --output-dir, or --configuration-output; module and package outputs conflict");
  const bool template_selected = FLAG_chat_template || FLAG_chat_template_file;
  if ((package && !tokenizer) || (module && (tokenizer || template_selected)) ||
      (template_selected && !tokenizer) || (tokenizer && !package && !inspect))
    return Error(
        "tokenizer is required for packages and accepted for inspection-only package preparation; chat-template requires tokenizer");
  if ((std::strcmp(FLAG_format, "bc") && std::strcmp(FLAG_format, "loom")) ||
      FLAG_prefill_capacity < 1 || FLAG_prefill_capacity > 2048 ||
      FLAG_context_capacity < FLAG_prefill_capacity ||
      FLAG_context_capacity > 262144)
    return Error("unsupported format or context/prefill capacities");
  std::string error;
  if (inspect && (module || package) &&
      SameDestination(FLAG_configuration_output,
                      module ? FLAG_output : FLAG_output_dir, &error))
    return Error(error);

  outcome = "input_unavailable";
  for (const auto *path : {FLAG_gguf, FLAG_tokenizer})
    if (path && !std::ifstream(path, std::ios::binary))
      return Error("cannot read required input");
  outcome = "compilation_failed";
  std::unique_ptr<GgufModelBuilder> builder;
  std::vector<std::string> members{FLAG_gguf};
  const auto parts = FLAG_gguf_part_list();
  for (iree_host_size_t i = 0; i < parts.count; ++i)
    members.emplace_back(parts.values[i].data, parts.values[i].size);
  for (const auto &path : members)
    if (!std::ifstream(path, std::ios::binary)) {
      outcome = "input_unavailable";
      return Error("cannot read GGUF member");
    }
  if (!(members.size() == 1
            ? GgufModelBuilder::Open(FLAG_gguf, &builder, &error)
            : GgufModelBuilder::OpenSplit(members, &builder, &error)))
    return Error(error);
  const auto platform = DetectPlatform(FLAG_platform ? FLAG_platform : "");
  if (!platform.profile)
    return Error(platform.diagnostic);
  if (!platform.diagnostic.empty())
    std::fprintf(stderr, "loomify-gguf: %s\n", platform.diagnostic.c_str());
  GgufBuildOptions build;
  build.platform = platform.profile->selector;
  build.prefill_capacity = FLAG_prefill_capacity;
  build.context_capacity = FLAG_context_capacity;
  if (FLAG_dflash)
    build.dflash_sidecar = FLAG_dflash;
  // Text-inclusive inspection needs the same declared helpers as export;
  // numerical-only inspection stays independent of all Loom resources.
  if (module || package || tokenizer)
    build.library_root = LibraryRoot(argv[0]).string();
  GgufPackageOptions options;
  if (package)
    options.output_directory = FLAG_output_dir;
  if (tokenizer)
    options.tokenizer = FLAG_tokenizer;
  if (FLAG_chat_template)
    options.template_name = FLAG_chat_template;
  if (FLAG_chat_template_file)
    options.template_file = FLAG_chat_template_file;
  options.format = std::strcmp(FLAG_format, "bc") == 0
                       ? LOOMC_SOURCE_FORMAT_BYTECODE
                       : LOOMC_SOURCE_FORMAT_TEXT;
  std::unique_ptr<GgufConfiguration> configuration;
  if (!builder->Configure(build, tokenizer ? &options : nullptr, &configuration,
                          &error))
    return Error(error);
  builder.reset();
  if (inspect && !Inspect(FLAG_configuration_output, *configuration, &error))
    return Error(error);
  if (!module && !package)
    return 0;
  // Native loaders validate only the selected products. Numerical export must
  // not require unrelated text or other-architecture products from the
  // inventory.
  if (build.library_root.empty())
    return Error("declared Loom resource root is missing");

  outcome = "internal_error";
  loomc_target_environment_t *environment = nullptr;
  if (!Check(loomc_target_environment_create_amdgpu(loomc_allocator_system(),
                                                    &environment)))
    return 1;
  Owner<loomc_target_environment_t, loomc_target_environment_release>
      environment_owner(environment, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment;
  loomc_context_options_t context_options{};
  context_options.next = &target;
  loomc_context_t *context = nullptr;
  if (!Check(loomc_context_create(&context_options, loomc_allocator_system(),
                                  &context)))
    return 1;
  Owner<loomc_context_t, loomc_context_release> context_owner(
      context, loomc_context_release);
  loomc_workspace_t *workspace = nullptr;
  if (!Check(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                    &workspace)))
    return 1;
  Owner<loomc_workspace_t, loomc_workspace_release> workspace_owner(
      workspace, loomc_workspace_release);
  outcome = "compilation_failed";
  if (package) {
    if (!configuration->WritePackage(context, workspace, &error))
      return Error(error);
  } else {
    std::unique_ptr<BuiltGgufModule> numerical;
    if (!configuration->BuildModule(context, workspace, &numerical, &error,
                                    &resources_unavailable, &internal_error))
      return Error(error);
    outcome = "internal_error";
    PrefillAuditReport audit;
    if (!AuditPrefill(numerical->module(), {}, {}, &audit, &error))
      return Error(error);
    prefill_audit = PrefillAuditJson(audit);
    std::fprintf(
        stderr,
        "prefill audit (static potential routes): %s; %zu findings, %zu exemptions, %zu unresolved; classified classes only\n",
        audit.verdict().c_str(), audit.finding_count, audit.exemption_count,
        audit.unresolved_count);
    if (FLAG_strict_prefill_audit && audit.verdict() != "pass") {
      outcome = audit.finding_count ? "prefill_fallback_detected"
                                    : "prefill_audit_incomplete";
      return Error(
          "strict prefill audit: " + audit.verdict() +
          "; see prefill_audit report (static policy, not numerical invalidity)");
    }
    if (!numerical->WriteModule(FLAG_output, options.format, &error))
      return Error(error);
  }
  return 0;
}

int main(int argc, char **argv) {
  int code = Run(argc, argv);
  if (!FLAG_check_result)
    return code;
  if (code == 0)
    outcome = "compiled";
  else if (resources_unavailable)
    outcome = "tooling_unavailable";
  else if (internal_error)
    outcome = "internal_error";
  const fs::path target(FLAG_check_result);
  const fs::path staging(std::string(FLAG_check_result) + ".pending");
  std::error_code ec;
  if (fs::exists(target, ec) || ec || !fs::create_directory(staging, ec) || ec)
    return Error("cannot create new check-result destination");
  const auto file = staging / "result.json";
  bool diagnostic_truncated = diagnostic.size() > 8192;
  if (diagnostic_truncated) {
    size_t end = 8192;
    while (end && (static_cast<unsigned char>(diagnostic[end]) & 0xc0) == 0x80)
      --end;
    diagnostic.resize(end);
  }
  const std::string contents =
      "{\"version\":1,\"outcome\":" + Json(outcome) +
      ",\"diagnostic\":" + Json(diagnostic) +
      ",\"diagnostic_truncated\":" + (diagnostic_truncated ? "true" : "false") +
      ",\"effective_template\":" + effective_template +
      ",\"prefill_audit\":" + prefill_audit + "}\n";
  bool ok = WriteText(file, contents);
  if (ok) {
    fs::rename(file, target, ec);
    ok = !ec;
  }
  std::error_code ignored;
  fs::remove_all(staging, ignored);
  return ok ? code : Error("cannot publish check-result");
}
