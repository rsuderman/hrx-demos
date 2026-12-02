// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/native/template_runner.h"

#include "lib/loom/native_linking.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/input.h"
#include "loom/runtime/program/json.h"
#include "loom/runtime/program/package.h"
#include "loom/runtime/program/program.h"
#include "loomc/target/vm.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <set>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace hrx::jinja {
namespace {
iree_string_view_t View(std::string_view value) {
  return iree_make_string_view(value.data(), value.size());
}

bool Fail(std::string message, std::string *error) {
  if (error)
    *error = std::move(message);
  return false;
}

bool RuntimeOk(iree_status_t status, std::string *error) {
  if (iree_status_is_ok(status))
    return true;
  char text[4096] = {};
  iree_host_size_t size = 0;
  iree_status_format(status, sizeof(text), text, &size);
  iree_status_ignore(status);
  return Fail(std::string(text, std::min<size_t>(size, sizeof(text) - 1)),
              error);
}

bool CompilerOk(loomc_status_t status, std::string *error) {
  if (loomc_status_is_ok(status)) {
    loomc_status_free(status);
    return true;
  }
  const auto message = loomc_status_message(status);
  const std::string copy(message.data, message.size);
  loomc_status_free(status);
  return Fail(copy, error);
}

namespace fs = std::filesystem;

struct HelperFile {
  std::string path;
  dev_t device;
  ino_t inode;
  off_t size;
  timespec changed;

  bool operator==(const HelperFile &other) const {
    return path == other.path && device == other.device &&
           inode == other.inode && size == other.size &&
           changed.tv_sec == other.changed.tv_sec &&
           changed.tv_nsec == other.changed.tv_nsec;
  }
};

bool ResolveHelpers(const GeneratedTemplate &generated, const std::string &root,
                    std::vector<HelperFile> *out, std::string *error,
                    bool *resources_unavailable) {
  std::error_code ec;
  const auto absolute_root = fs::canonical(root, ec);
  if (root.empty() || ec || !fs::is_directory(absolute_root, ec)) {
    if (resources_unavailable)
      *resources_unavailable = true;
    return Fail("template helper root must be an existing directory", error);
  }
  for (const auto &helper : generated.helper_requirements) {
    const fs::path relative(helper);
    if (relative.empty() || relative.is_absolute() || relative.has_root_path())
      return Fail("invalid template helper resource: " + helper, error);
    for (const auto &part : relative)
      if (part.empty() || part == "." || part == "..")
        return Fail("invalid template helper resource: " + helper, error);
    // BUILD-owned resources can be runfile symlinks. Resolve their identities
    // before caching, so a different cwd or symlink target cannot reuse them.
    const auto path = absolute_root / relative;
    const auto canonical = fs::canonical(path, ec);
    struct stat info {};
    if (ec || ::stat(canonical.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) {
      if (resources_unavailable)
        *resources_unavailable = true;
      return Fail("missing template helper resource: " + path.string(), error);
    }
    // Preserve read-access checks even on cache hits. No helper bytes are
    // reread on a hit. File identity and ctime catch same-size replacements and
    // edits whose original mtime is restored.
    if (!std::ifstream(canonical, std::ios::binary)) {
      if (resources_unavailable)
        *resources_unavailable = true;
      return Fail("cannot read selected Loom resource: " + path.string(),
                  error);
    }
#if defined(__APPLE__)
    const auto changed = info.st_ctimespec;
#else
    const auto changed = info.st_ctim;
#endif
    out->push_back(
        {canonical.string(), info.st_dev, info.st_ino, info.st_size, changed});
  }
  return true;
}

template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;

struct HelperSet {
  std::vector<HelperFile> files;
  std::vector<Owner<loomc_module_t, loomc_module_release>> modules;
  std::vector<loomc_link_module_provider_t> providers;
  Owner<loomc_link_index_t, loomc_link_index_release> index{
      nullptr, loomc_link_index_release};
};

bool CreateWorkspace(loomc_workspace_t **out, std::string *error,
                     bool *internal_error) {
  if (CompilerOk(loomc_workspace_create(nullptr, loomc_allocator_system(), out),
                 error))
    return true;
  if (internal_error)
    *internal_error = true;
  return false;
}

// Only immutable compiler infrastructure and bounded helper snapshots persist
// across calls. Generated modules and their workspace are invocation-owned.
class TemplateCompiler {
public:
  bool GetHelpers(std::vector<HelperFile> files, bool library_helpers,
                  std::shared_ptr<const HelperSet> *out, std::string *error,
                  bool *resources_unavailable, bool *internal_error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!linker_ && !Initialize(error)) {
      if (internal_error)
        *internal_error = true;
      return false;
    }
    auto entry =
        std::find_if(cache_.begin(), cache_.end(), [&](const auto &candidate) {
          return candidate->files == files;
        });
    if (entry == cache_.end()) {
      auto loaded = std::make_shared<HelperSet>();
      loaded->files = std::move(files);
      if (!Load(loaded.get(), error, resources_unavailable, internal_error))
        return false;
      cache_.push_front(std::move(loaded));
      constexpr size_t kMaxHelperSets = 16;
      if (cache_.size() > kMaxHelperSets)
        cache_.pop_back();
    } else {
      cache_.splice(cache_.begin(), cache_, entry);
    }
    auto &found = cache_.front();
    if (library_helpers && !found->index && !found->providers.empty()) {
      loomc_link_index_t *index = nullptr;
      if (!hrx::loom::IndexLinkProducts(context_.get(), found->providers,
                                        &index, error, internal_error))
        return false;
      found->index.reset(index);
    }
    *out = found;
    return true;
  }

  loomc_target_environment_t *target() const { return target_.get(); }
  loomc_context_t *context() const { return context_.get(); }
  loomc_linker_t *linker() const { return linker_.get(); }

private:
  bool Initialize(std::string *error) {
    loomc_target_environment_t *raw_target = nullptr;
    if (!CompilerOk(loomc_target_environment_create_vm(loomc_allocator_system(),
                                                       &raw_target),
                    error))
      return false;
    Owner<loomc_target_environment_t, loomc_target_environment_release> target(
        raw_target, loomc_target_environment_release);
    loomc_context_target_options_t target_options{};
    target_options.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target_options.target_environment = target.get();
    loomc_context_options_t options{};
    options.next = &target_options;
    loomc_context_t *raw_context = nullptr;
    if (!CompilerOk(loomc_context_create(&options, loomc_allocator_system(),
                                         &raw_context),
                    error))
      return false;
    Owner<loomc_context_t, loomc_context_release> context(
        raw_context, loomc_context_release);
    loomc_linker_t *raw_linker = nullptr;
    if (!CompilerOk(loomc_linker_create(context.get(), nullptr,
                                        loomc_allocator_system(), &raw_linker),
                    error))
      return false;
    target_ = std::move(target);
    context_ = std::move(context);
    linker_.reset(raw_linker);
    return true;
  }

  bool Load(HelperSet *helpers, std::string *error, bool *resources_unavailable,
            bool *internal_error) {
    if (helpers->files.empty())
      return true;
    loomc_workspace_t *raw_workspace = nullptr;
    if (!CreateWorkspace(&raw_workspace, error, internal_error))
      return false;
    Owner<loomc_workspace_t, loomc_workspace_release> workspace(
        raw_workspace, loomc_workspace_release);
    for (const auto &file : helpers->files) {
      loomc_module_t *module = nullptr;
      if (!hrx::loom::ReadLinkProduct(context_.get(), workspace.get(),
                                      file.path, &module, error,
                                      resources_unavailable, internal_error))
        return false;
      helpers->modules.emplace_back(module, loomc_module_release);
      helpers->providers.push_back({module,
                                    loomc_make_cstring_view(file.path.c_str()),
                                    LOOMC_LINK_PROVIDER_ROLE_INPUT});
    }
    return true;
  }

  std::mutex mutex_;
  Owner<loomc_target_environment_t, loomc_target_environment_release> target_{
      nullptr, loomc_target_environment_release};
  Owner<loomc_context_t, loomc_context_release> context_{nullptr,
                                                         loomc_context_release};
  Owner<loomc_linker_t, loomc_linker_release> linker_{nullptr,
                                                      loomc_linker_release};
  std::list<std::shared_ptr<HelperSet>> cache_;
};

bool LinkInMemory(const GeneratedTemplate &generated,
                  const std::vector<std::string> &entrypoints,
                  std::vector<HelperFile> files, bool library_helpers,
                  bool bytecode, loomc_target_environment_t **target,
                  loom_runtime_package_t **package, std::string *error,
                  bool *resources_unavailable, bool *internal_error) {
  static TemplateCompiler compiler;
  std::shared_ptr<const HelperSet> helpers;
  if (!compiler.GetHelpers(std::move(files), library_helpers, &helpers, error,
                           resources_unavailable, internal_error))
    return false;
  loomc_workspace_t *raw_workspace = nullptr;
  if (!CreateWorkspace(&raw_workspace, error, internal_error))
    return false;
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      raw_workspace, loomc_workspace_release);

  std::vector<const char *> roots;
  roots.reserve(entrypoints.size());
  for (const auto &entrypoint : entrypoints)
    roots.push_back(entrypoint.c_str());
  loomc_module_t *raw_linked = nullptr;
  const std::vector<loomc_link_module_provider_t> no_primary_helpers;
  if (!hrx::loom::LinkPreparedProducts(
          compiler.context(), compiler.linker(), workspace.get(),
          library_helpers ? helpers->index.get() : nullptr,
          library_helpers ? no_primary_helpers : helpers->providers,
          generated.source, roots, &raw_linked, error, internal_error))
    return false;
  Owner<loomc_module_t, loomc_module_release> linked(raw_linked,
                                                     loomc_module_release);
  if (!hrx::loom::RequireRootDefinitions(compiler.context(), linked.get(),
                                         roots, error, internal_error))
    return false;

  if (internal_error)
    *internal_error = true;
  loomc_module_serialize_options_t options{};
  options.format =
      bytecode ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
  loomc_source_t *raw_source = nullptr;
  if (!CompilerOk(loomc_module_serialize_to_source(linked.get(), &options,
                                                   loomc_allocator_system(),
                                                   &raw_source),
                  error))
    return false;
  Owner<loomc_source_t, loomc_source_release> source(raw_source,
                                                     loomc_source_release);
  const auto bytes = loomc_source_contents(source.get());
  const loom_runtime_package_file_t file{
      IREE_SV("template.loom"),
      iree_make_const_byte_span(bytes.data, bytes.data_length)};
  *target = compiler.target();
  return RuntimeOk(loom_runtime_package_create(IREE_SV("package.json"), 1,
                                               &file, iree_allocator_system(),
                                               package),
                   error);
}
} // namespace

struct PreparedTemplate::Impl {
  ~Impl() {
    loom_runtime_program_free(program);
    iree_vm_buffer_release(empty_call);
    iree_vm_module_release(input);
    iree_vm_module_release(json);
    iree_vm_environment_free(environment);
  }

  bool Initialize(const GeneratedTemplate &generated,
                  const std::vector<std::string> &entrypoints,
                  const std::string &helper_root, bool bytecode,
                  bool library_helpers, std::string *error,
                  const iree_tokenizer_t *tokenizer,
                  bool *resources_unavailable, bool *internal_error) {
    std::vector<HelperFile> helpers;
    if (!ResolveHelpers(generated, helper_root, &helpers, error,
                        resources_unavailable))
      return false;
    loomc_target_environment_t *target = nullptr;
    loom_runtime_package_t *raw_package = nullptr;
    if (!LinkInMemory(generated, entrypoints, std::move(helpers),
                      library_helpers, bytecode, &target, &raw_package, error,
                      resources_unavailable, internal_error))
      return false;
    Owner<loom_runtime_package_t, loom_runtime_package_release> package(
        raw_package, loom_runtime_package_release);
    if (!RuntimeOk(
            iree_vm_environment_allocate(iree_allocator_system(), &environment),
            error) ||
        !RuntimeOk(
            iree_vm_ref_types_resolve(iree_vm_environment_lookup_ref_type_table(
                                          environment, IREE_SV("vm")),
                                      &types),
            error) ||
        !RuntimeOk(loom_runtime_json_module_create(
                       environment, iree_allocator_system(), &json),
                   error) ||
        !RuntimeOk(loom_runtime_input_module_create(
                       environment, tokenizer, iree_allocator_system(), &input),
                   error))
      return false;
    iree_vm_module_t *libraries[] = {json, input};
    std::vector<iree_string_view_t> runtime_roots;
    runtime_roots.reserve(entrypoints.size());
    for (const auto &entrypoint : entrypoints)
      runtime_roots.push_back(View(entrypoint));
    loom_runtime_sources_t sources{};
    sources.package = package.get();
    loom_runtime_compilation_report_t report{};
    const auto status = loom_runtime_program_allocate(
        target, environment, &sources, IREE_SV("template.loom"),
        runtime_roots.size(), runtime_roots.data(),
        iree_vm_module_span_from_array(libraries), &report,
        iree_allocator_system(), &program);
    package.reset();
    if (!RuntimeOk(status, error)) {
      if (internal_error && report.diagnostic_count)
        *internal_error = false;
      if (error)
        for (iree_host_size_t i = 0; i < report.diagnostic_count; ++i) {
          const auto &entry = report.diagnostics[i];
          error->append("\n").append(
              entry.message,
              std::min<uint64_t>(entry.message_length, sizeof(entry.message)));
        }
      return false;
    }
    entries.resize(runtime_roots.size());
    for (size_t i = 0; i < runtime_roots.size(); ++i)
      if (!RuntimeOk(loom_runtime_program_lookup(program, runtime_roots[i],
                                                 &entries[i]),
                     error))
        return false;
    return true;
  }

  iree_vm_environment_t *environment = nullptr;
  iree_vm_module_t *json = nullptr;
  iree_vm_module_t *input = nullptr;
  loom_runtime_program_t *program = nullptr;
  iree_vm_ref_types_t types{};
  std::vector<iree_vm_function_t> entries;
  std::mutex invocation_mutex;
  iree_vm_buffer_t *empty_call = nullptr;
};

PreparedTemplate::PreparedTemplate(std::shared_ptr<Impl> impl, size_t entry)
    : impl_(std::move(impl)), entry_(entry) {}
PreparedTemplate::~PreparedTemplate() = default;

bool PreparedTemplate::Prepare(
    const GeneratedTemplate &generated, const std::string &helper_root,
    const std::string & /*scratch_parent*/, bool bytecode,
    std::unique_ptr<PreparedTemplate> *out, std::string *error,
    const iree_tokenizer_t *tokenizer, bool *resources_unavailable,
    bool *internal_error) {
  if (!out)
    return Fail("template output must not be null", error);
  std::vector<std::unique_ptr<PreparedTemplate>> batch;
  if (!PrepareRoots(generated, {generated.entrypoint}, helper_root, bytecode,
                    false, &batch, error, tokenizer, resources_unavailable,
                    internal_error))
    return false;
  *out = std::move(batch.front());
  return true;
}

bool PreparedTemplate::PrepareBatch(
    const GeneratedTemplate &combined,
    const std::vector<std::string> &entrypoints, const std::string &helper_root,
    bool bytecode, std::vector<std::unique_ptr<PreparedTemplate>> *out,
    std::string *error, const iree_tokenizer_t *tokenizer,
    bool *resources_unavailable, bool *internal_error) {
  return PrepareRoots(combined, entrypoints, helper_root, bytecode, true, out,
                      error, tokenizer, resources_unavailable, internal_error);
}

bool PreparedTemplate::PrepareRoots(
    const GeneratedTemplate &combined,
    const std::vector<std::string> &entrypoints, const std::string &helper_root,
    bool bytecode, bool library_helpers,
    std::vector<std::unique_ptr<PreparedTemplate>> *out, std::string *error,
    const iree_tokenizer_t *tokenizer, bool *resources_unavailable,
    bool *internal_error) {
  if (error)
    error->clear();
  if (!out)
    return Fail("template output must not be null", error);
  if (combined.source.empty() || entrypoints.empty())
    return Fail("template source and entrypoint must be nonempty", error);
  std::set<std::string> roots;
  for (const auto &entrypoint : entrypoints) {
    if (entrypoint.empty() || entrypoint.find('\0') != std::string::npos)
      return Fail("template source and entrypoint must be nonempty", error);
    if (!roots.insert(entrypoint).second)
      return Fail("duplicate template entrypoint: " + entrypoint, error);
  }
  auto impl = std::make_shared<Impl>();
  if (internal_error)
    *internal_error = false;
  if (!impl->Initialize(combined, entrypoints, helper_root, bytecode,
                        library_helpers, error, tokenizer,
                        resources_unavailable, internal_error))
    return false;
  std::vector<std::unique_ptr<PreparedTemplate>> batch;
  batch.reserve(entrypoints.size());
  for (size_t i = 0; i < entrypoints.size(); ++i)
    batch.emplace_back(new PreparedTemplate(impl, i));
  *out = std::move(batch);
  if (internal_error)
    *internal_error = false;
  return true;
}

bool PreparedTemplate::Render(std::string_view environment_json,
                              std::string *out, std::string *error,
                              int32_t *native_status_code) {
  if (error)
    error->clear();
  if (native_status_code)
    *native_status_code = IREE_STATUS_OK;
  if (!out) {
    if (native_status_code)
      *native_status_code = IREE_STATUS_INVALID_ARGUMENT;
    return Fail("rendered output must not be null", error);
  }
  std::lock_guard<std::mutex> lock(impl_->invocation_mutex);
  iree_vm_buffer_t *input = nullptr;
  auto status =
      iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                           iree_make_const_byte_span(environment_json.data(),
                                                     environment_json.size()),
                           1, iree_allocator_system(), &input);
  if (native_status_code)
    *native_status_code = iree_status_code(status);
  if (!RuntimeOk(status, error))
    return false;
  iree_vm_variant_t argument =
      iree_vm_buffer_variant_from_ptr_move(&impl_->types, &input);
  iree_vm_variant_t result = {0};
  status = iree_vm_invoke(loom_runtime_program_invocation(impl_->program),
                          impl_->entries[entry_],
                          iree_vm_variant_span_from_ptr(&argument, 1),
                          iree_vm_variant_span_from_ptr(&result, 1));
  std::string rendered;
  if (iree_status_is_ok(status)) {
    iree_vm_buffer_t *buffer = nullptr;
    status = iree_vm_buffer_ptr_from_variant_borrowed(&impl_->types, result,
                                                      &buffer);
    if (iree_status_is_ok(status)) {
      if (!buffer)
        status = iree_make_status(IREE_STATUS_INTERNAL, "null rendered buffer");
      else if (iree_vm_buffer_length(buffer))
        rendered.assign(
            static_cast<const char *>(iree_vm_buffer_const_data(buffer)),
            iree_vm_buffer_length(buffer));
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_ptr(&result, 1));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_ptr(&argument, 1));
  if (native_status_code)
    *native_status_code = iree_status_code(status);
  if (!RuntimeOk(status, error))
    return false;
  *out = std::move(rendered);
  return true;
}

bool PreparedTemplate::SelectFormat(std::string_view environment_json,
                                    int64_t *format_id, int64_t *startup_mode,
                                    std::string *error) {
  if (error)
    error->clear();
  if (!format_id || !startup_mode)
    return Fail("selector outputs must not be null", error);
  std::lock_guard<std::mutex> lock(impl_->invocation_mutex);
  iree_vm_buffer_t *input = nullptr;
  if (!RuntimeOk(iree_vm_buffer_clone(
                     IREE_VM_BUFFER_ACCESS_FLAG_READ,
                     iree_make_const_byte_span(environment_json.data(),
                                               environment_json.size()),
                     1, iree_allocator_system(), &input),
                 error))
    return false;
  iree_vm_variant_t argument =
      iree_vm_buffer_variant_from_ptr_move(&impl_->types, &input);
  iree_vm_variant_t results[2] = {};
  auto status = iree_vm_invoke(loom_runtime_program_invocation(impl_->program),
                               impl_->entries[entry_],
                               iree_vm_variant_span_from_ptr(&argument, 1),
                               iree_vm_variant_span_from_array(results));
  int64_t selected_format = 0, selected_startup = 0;
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[0], &selected_format);
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[1], &selected_startup);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_ptr(&argument, 1));
  if (!RuntimeOk(status, error))
    return false;
  *format_id = selected_format;
  *startup_mode = selected_startup;
  return true;
}

bool PreparedTemplate::SelectAdaptation(
    std::string_view environment_json, std::string_view message_json,
    int64_t message_index, std::string_view call_json, int64_t call_index,
    bool has_call, int64_t *mask, int64_t *mode, std::string *error) {
  if (error)
    error->clear();
  if (!mask || !mode)
    return Fail("selector outputs must not be null", error);
  std::lock_guard<std::mutex> lock(impl_->invocation_mutex);
  if (!has_call && !impl_->empty_call &&
      !RuntimeOk(iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                                      iree_make_const_byte_span(nullptr, 0), 1,
                                      iree_allocator_system(),
                                      &impl_->empty_call),
                 error))
    return false;
  iree_vm_variant_t arguments[6] = {}, results[2] = {};
  const std::pair<size_t, std::string_view> buffers[] = {
      {0, environment_json}, {1, message_json}, {3, call_json}};
  for (const auto &[index, bytes] : buffers) {
    if (index == 3 && !has_call)
      continue;
    iree_vm_buffer_t *input = nullptr;
    auto status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(bytes.data(), bytes.size()), 1,
        iree_allocator_system(), &input);
    if (!iree_status_is_ok(status)) {
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
      return RuntimeOk(status, error);
    }
    arguments[index] =
        iree_vm_buffer_variant_from_ptr_move(&impl_->types, &input);
  }
  if (!has_call) {
    auto *empty_call = impl_->empty_call;
    iree_vm_buffer_retain(empty_call);
    arguments[3] =
        iree_vm_buffer_variant_from_ptr_move(&impl_->types, &empty_call);
  }
  arguments[2] = iree_vm_variant_from_i64(message_index);
  arguments[4] = iree_vm_variant_from_i64(call_index);
  arguments[5] = iree_vm_variant_from_i32(has_call ? 1 : 0);
  auto status = iree_vm_invoke(loom_runtime_program_invocation(impl_->program),
                               impl_->entries[entry_],
                               iree_vm_variant_span_from_array(arguments),
                               iree_vm_variant_span_from_array(results));
  int64_t selected_mask = 0, selected_mode = 0;
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[0], &selected_mask);
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[1], &selected_mode);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  if (!RuntimeOk(status, error))
    return false;
  *mask = selected_mask;
  *mode = selected_mode;
  return true;
}

} // namespace hrx::jinja
