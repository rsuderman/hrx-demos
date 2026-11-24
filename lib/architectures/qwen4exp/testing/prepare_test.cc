// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loom/native_linking.h"
#include "lib/loomify/architectures/qwen4exp.h"
#include "lib/loomify/testing/prepare_vm.h"
#include "lib/loomify/token_policy.h"
#include "loomc/target/vm.h"
#include "tools/model/architectures/qwen4exp.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <sstream>

namespace hrx::loomify_gguf::testing {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Path(const char *leaf) {
  std::filesystem::path root =
      std::getenv("TEST_SRCDIR") ? std::getenv("TEST_SRCDIR") : ".";
  root /=
      std::getenv("TEST_WORKSPACE") ? std::getenv("TEST_WORKSPACE") : "_main";
  return (root / "lib/architectures/qwen4exp" / leaf).string();
}
std::vector<int64_t> Words(const std::vector<uint8_t> &bytes,
                           unsigned width = 8) {
  EXPECT_EQ(bytes.size() % width, 0u);
  std::vector<int64_t> out;
  for (size_t i = 0; i + width <= bytes.size(); i += width) {
    uint64_t n = 0;
    for (unsigned j = 0; j < width; ++j)
      n |= uint64_t(bytes[i + j]) << (8 * j);
    out.push_back(int64_t(n));
  }
  return out;
}
std::string Config(int64_t T, int64_t C) {
#ifdef LOOMIFY_FLASH_REAL_ASSETS
  const char *dir = std::getenv("HRX_FLASH_NEXT_GGUF_DIR");
  if (!dir) {
    ADD_FAILURE() << "HRX_FLASH_NEXT_GGUF_DIR required";
    return {};
  }
  struct Close {
    void operator()(FILE *f) const {
      if (f)
        std::fclose(f);
    }
  };
  std::vector<std::unique_ptr<FILE, Close>> files;
  std::vector<FILE *> raw;
  for (unsigned i = 1; i <= 4; ++i) {
    files.emplace_back(std::fopen(
        (std::string(dir) + "/model-0000" + std::to_string(i) + ".gguf")
            .c_str(),
        "rb"));
    if (!files.back()) {
      ADD_FAILURE() << "missing split input";
      return {};
    }
    raw.push_back(files.back().get());
  }
  model::GgufCatalogSet set;
  model::ModelDescriptor descriptor;
  std::string error;
  if (!model::ReadGgufCatalogSet(raw, &set, &error) ||
      !model::ReadQwen4ExpDescriptor(set.merged, &descriptor, &error) ||
      !model::ResolveQwen4ExpVocabulary(raw.front(), set.merged, &descriptor,
                                        &error)) {
    ADD_FAILURE() << error;
    return {};
  }
  ConfigurationSettings settings;
  settings.token_capacity = T;
  settings.context_capacity = C;
  settings.weight_members = {"primary", "part1", "part2", "part3"};
  ConfigurationFacts facts;
  if (!EmitQwen4ExpConfiguration(descriptor, "primary", settings, &facts,
                                 &error)) {
    ADD_FAILURE() << error;
    return {};
  }
  return facts.source;
#else
  const int64_t recurrent = 115642624, qsa = 12 * (2112 * C + 768);
  std::ostringstream out;
  out << "config.def @qwen4exp.model.token_capacity = " << T << " : index\n"
      << "config.def @qwen4exp.model.context_capacity = " << C << " : index\n";
  for (auto [name, n] : std::map<std::string, int64_t>{
           {"hidden_capacity_bytes", T * 20480},
           {"private_row_stride", 256 + recurrent + qsa + 2048 + 256},
           {"recurrent_origin", 256},
           {"recurrent_state_bytes", recurrent},
           {"qsa_origin", 256 + recurrent},
           {"qsa_state_bytes", qsa},
           {"token_history_origin", 256 + recurrent + qsa},
           {"progress_origin", 256 + recurrent + qsa + 2048}})
    out << "config.def @qwen4exp.model." << name << " = " << n << " : i64\n";
  return out.str() +
         EmitWeightSourceConfiguration({"primary", "part1", "part2", "part3"});
#endif
}
bool RunProfile(const std::string &config, bool bc,
                const PreparationRequest &request, PreparationObservation *out,
                std::string *error) {
  auto ok = [&](loomc_status_t status) {
    bool valid = loomc_status_is_ok(status);
    if (!valid) {
      auto m = loomc_status_message(status);
      error->assign(m.data, m.size);
    }
    loomc_status_free(status);
    return valid;
  };
  loomc_target_environment_t *e = nullptr;
  if (!ok(loomc_target_environment_create_vm(loomc_allocator_system(), &e)))
    return false;
  Owner<loomc_target_environment_t, loomc_target_environment_release> env(
      e, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = e;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *c = nullptr;
  if (!ok(loomc_context_create(&options, loomc_allocator_system(), &c)))
    return false;
  Owner<loomc_context_t, loomc_context_release> context(c,
                                                        loomc_context_release);
  loomc_workspace_t *w = nullptr;
  if (!ok(loomc_workspace_create(nullptr, loomc_allocator_system(), &w)))
    return false;
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      w, loomc_workspace_release);
  loomc_module_t *m = nullptr;
  if (!loom::LinkConfiguredProducts(
          c, w, config + EmitTerminalMarkerSource("<|im_end|>"),
          {Path(bc ? "prepare_library.loombc" : "prepare.loom")}, {"prepare"},
          &m, error))
    return false;
  Owner<loomc_module_t, loomc_module_release> module(m, loomc_module_release);
  return RunPreparation(e, c, w, m, request, out, error);
}
TEST(FlashPreparation, CompleteCurrentAbiAndFourMemberStages) {
  for (bool bc : {false, true})
    for (auto [T, C] : std::vector<std::pair<int64_t, int64_t>>{
             {8, 128}, {17, 2048}, {8, 262144}}) {
      SCOPED_TRACE(::testing::Message()
                   << "T=" << T << " C=" << C << " BC=" << bc);
      PreparationRequest r;
      r.prefill = T;
      r.context = C;
      r.pool = 0;
      r.weights = "primary";
      r.shapes = {{1, 1}, {T, 1}, {T, 2}};
      PreparationObservation out;
      std::string error;
      ASSERT_TRUE(RunProfile(Config(T, C), bc, r, &out, &error)) << error;
      const int64_t recurrent = 115642624, qsa = 12 * (2112 * C + 768),
                    cache = 256 + recurrent;
      const int64_t tokens = cache + qsa, progress = tokens + 2048,
                    stride = progress + 256;
      std::vector<int64_t> allocations;
      for (auto [bytes, clear] :
           std::vector<std::pair<int64_t, int64_t>>{{T * 20480, T * 20480},
                                                    {stride, stride},
                                                    {4192, 0},
                                                    {512, 0},
                                                    {4096, 0},
                                                    {64, 0},
                                                    {0, 0},
                                                    {0, 0},
                                                    {0, 0},
                                                    {0, 0},
                                                    {0, 0}}) {
        allocations.insert(allocations.end(), {bytes, 256, clear});
      }
      EXPECT_EQ(Words(out.buffers[2]), allocations);
      EXPECT_EQ(Words(out.buffers[3]),
                (std::vector<int64_t>{0, 12, cache, qsa, tokens, 2048, progress,
                                      32}));
      std::vector<int64_t> origins(64, 0);
      origins[0] = origins[1] = 256;
      origins[2] = cache;
      EXPECT_EQ(Words(out.buffers[4]), origins);
      EXPECT_EQ(Words(out.buffers[5]), std::vector<int64_t>(64, 0));
      EXPECT_EQ(
          Words(out.buffers[6]),
          (std::vector<int64_t>{64, 512, 0, 384, 256, stride, recurrent, 1}));
      EXPECT_EQ(Words(out.buffers[0], 4),
                (std::vector<int64_t>{101, 102, 3, 0}));
      EXPECT_EQ(std::string(out.buffers[1].begin(), out.buffers[1].end()),
                "<|im_end|>");
      EXPECT_EQ(out.effective_prefill, T);
      EXPECT_EQ(out.shared, 5);
      ASSERT_EQ(out.stages.size(), 5u);
      ASSERT_EQ(out.parameters.size(), 5u);
      ASSERT_EQ(out.source_files.size(), 5u);
      const std::vector<int64_t> tags{T, 1, 1, T, T};
      for (size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(out.stages[i].root, "generated.qwen4exp_epoch");
        EXPECT_EQ(out.stages[i].tag, tags[i]);
        EXPECT_EQ(out.parameters[i].binding, 0);
        EXPECT_EQ(out.parameters[i].stage, 101 + i);
        // The existing observer's `source` field records native input slot2;
        // it separately resolves and checks source ID slot3 before recording
        // path.
        EXPECT_EQ(out.parameters[i].source, 0);
        EXPECT_TRUE(out.parameters[i].directory.empty());
        EXPECT_EQ(out.parameters[i].path, "primary");
        EXPECT_EQ(out.parameters[i].policy, "weights.loom");
        EXPECT_EQ(
            out.source_files[i],
            (std::vector<std::pair<std::string, std::string>>{
                {"", "primary"}, {"", "part1"}, {"", "part2"}, {"", "part3"}}));
      }
    }
}
TEST(FlashPreparation, RejectsUnsupportedProfilesAndMissingConfiguration) {
  const auto config = Config(8, 128);
  for (bool bc : {false, true}) {
    for (unsigned bad = 0; bad < 13; ++bad) {
      SCOPED_TRACE(::testing::Message() << "bad=" << bad << " BC=" << bc);
      PreparationRequest r;
      r.prefill = 8;
      r.context = 128;
      r.pool = 0;
      r.shapes = {{1, 1}, {8, 1}};
      switch (bad) {
      case 0:
        r.prefill = 7;
        break;
      case 1:
        r.context = 64;
        break;
      case 2:
        r.pool = 128;
        break;
      case 3:
        r.rows = 2;
        break;
      case 4:
        r.pins = 1;
        break;
      case 5:
        r.draft_depth = 1;
        break;
      case 6:
        r.options_fields = 1;
        break;
      case 7:
        r.options_type = 0;
        break;
      case 8:
        r.shapes.clear();
        break;
      case 9:
        r.shapes = {{9, 1}};
        break;
      case 10:
        r.shapes = {{0, 1}};
        break;
      case 11:
        r.shapes = {{1, 2}};
        break;
      case 12:
        r.shapes = {{8, 0}};
        break;
      }
      PreparationObservation out;
      std::string error;
      EXPECT_FALSE(RunProfile(config, bc, r, &out, &error));
      EXPECT_FALSE(error.empty());
    }
    PreparationRequest r;
    PreparationObservation out;
    std::string error;
    EXPECT_FALSE(RunProfile("", bc, r, &out, &error));
  }
}
} // namespace
} // namespace hrx::loomify_gguf::testing
