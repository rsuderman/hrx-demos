// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/tokenizer.h"
#include "loom/runtime/testing/application.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/testing/model.h"

namespace {

struct Model {
  loom_serve_text_model_t *value = nullptr;
  ~Model() { IREE_EXPECT_OK(loom_serve_text_model_free(value)); }
};

void Encode(const iree_tokenizer_t *tokenizer, const std::string &text,
            std::vector<int32_t> *ids) {
  ids->resize(128);
  iree_host_size_t count = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode(tokenizer, iree_make_cstring_view(text.c_str()),
                            IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
                            iree_tokenizer_make_token_output(
                                ids->data(), nullptr, nullptr, ids->size()),
                            iree_allocator_system(), &count));
  ids->resize(count);
}

void Generate(loom_serve_text_row_t *row, const std::vector<int32_t> &prompt,
              size_t count, std::vector<int32_t> *generated) {
  IREE_ASSERT_OK(
      loom_serve_text_row_prefill(row, prompt.size(), prompt.data()));
  generated->clear();
  for (size_t i = 0; i < count; ++i) {
    if (i)
      IREE_ASSERT_OK(loom_serve_text_row_decode(row));
    generated->push_back(loom_serve_text_row_token(row));
  }
  EXPECT_EQ(loom_serve_text_row_position(row), prompt.size() + count - 1);
}

void Reset(loom_serve_text_row_t *row) {
  ASSERT_GT(loom_serve_text_row_pool_usage(row), 0u);
  IREE_ASSERT_OK(loom_serve_text_row_reset(row));
  EXPECT_EQ(loom_serve_text_row_position(row), 0u);
  EXPECT_EQ(loom_serve_text_row_pool_usage(row), 0u);
}

// This smoke consumes less than one page. Copy each plane's live prefix
// through the row's logical map so the comparison ignores physical page IDs.
void ReadLiveKv(loom_serve_text_row_t *row, std::vector<uint8_t> *bytes) {
  const auto &state = row->model->state;
  const auto &storage = state.storage;
  const auto position = loom_serve_text_row_position(row);
  ASSERT_GT(position, 0u);
  ASSERT_LT(position, storage.block_size);
  ASSERT_EQ(row->state->block_count, 1u);
  const uint32_t page =
      state.cache.maps[row->state->index * storage.blocks_per_row];
  bytes->resize(position * storage.page_bytes / storage.block_size);
  size_t offset = 0;
  for (size_t i = 0; i < storage.region_count; ++i) {
    const auto &region = storage.regions[i];
    const auto &planes = region.blocks;
    auto *buffer = state.memory.buffers[region.allocation];
    ASSERT_TRUE(buffer);
    ASSERT_EQ(planes.block_bytes % storage.block_size, 0u);
    iree_hal_transfer_region_t transfer{};
    transfer.row_length = position * (planes.block_bytes / storage.block_size);
    transfer.row_count = 1;
    transfer.slice_count = 1;
    for (size_t plane = 0; plane < planes.count; ++plane) {
      ASSERT_LE(offset + transfer.row_length, bytes->size());
      iree_hal_transfer_operation_t download{};
      download.type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD;
      download.download.source_buffer =
          loom_runtime_virtual_buffer_handle(buffer);
      download.download.source_offset =
          planes.origin + plane * planes.stride + page * planes.block_bytes;
      download.download.target = bytes->data() + offset;
      download.download.region = &transfer;
      uint64_t completion = 0;
      IREE_ASSERT_OK(loom_runtime_execution_feedback(row->model->execution, 1,
                                                     &download, &completion));
      IREE_ASSERT_OK(loom_runtime_execution_feedback_wait(row->model->execution,
                                                          completion));
      offset += transfer.row_length;
    }
  }
  ASSERT_GT(offset, 0u);
  ASSERT_EQ(offset, bytes->size());
}

TEST(TinyStories, GreedyAndReset) {
  const char *manifest = std::getenv("TINYSTORIES_PACKAGE");
  const char *oracle = std::getenv("TINYSTORIES_TOKEN_ORACLE");
  const char *completion = std::getenv("TINYSTORIES_COMPLETION");
  ASSERT_TRUE(manifest && oracle && completion);
  std::ifstream reference(oracle);
  size_t input_count = 0, output_count = 0;
  ASSERT_TRUE(reference >> input_count >> output_count);
  ASSERT_GT(input_count, 0u);
  ASSERT_LE(input_count, 8u);
  ASSERT_EQ(output_count, 32u);
  std::vector<int32_t> expected_input(input_count),
      expected_output(output_count);
  for (auto &id : expected_input)
    ASSERT_TRUE(reference >> id);
  for (auto &id : expected_output)
    ASSERT_TRUE(reference >> id);

  loom_serve::testing::ModelDocument document;
  IREE_ASSERT_OK(document.Load(manifest));
  const auto &config = document.value();

  auto application_options = loom_runtime_test_application_options_default();
  application_options.memory_limit = 256 * 1024 * 1024;
  loom_runtime_test_application_t *application = nullptr;
  IREE_ASSERT_OK(loom_runtime_test_application_acquire(
      &application_options, iree_allocator_system(), &application));
  auto *device = loom_runtime_test_application_device_at(application, 0);
  auto *group = loom_runtime_test_application_device_group(application);
  auto *pool = loom_runtime_device_group_pool_at(group, 0);

  loom_serve_text_options_t options{};
  options.mode = LOOM_SERVE_TEXT_MODE_GENERATE;
  options.sources = config.sources;
  options.prefill_capacity = config.text.prefill_capacity;
  options.context_capacity = config.text.context_capacity;
  options.row_count = 1;
  options.pool_capacity = config.text.context_capacity;
  options.span_capacity = 1;
  options.weights_path = config.text.weights;
  options.tokenizer_path = config.text.tokenizer;
  options.options = config.options;
  options.kernel_sanitizer.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS;
  options.kernel_sanitizer.structure_size = sizeof(loomc_sanitizer_options_t);
  Model model;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device, pool, &options, iree_allocator_system(), &model.value));
  auto *row = loom_serve_text_model_row(model.value, 0);
  const auto *tokenizer = loom_serve_text_model_tokenizer(model.value);
  ASSERT_TRUE(row && tokenizer);

  std::vector<int32_t> prompt, other_prompt, first, other, replay;
  ASSERT_NO_FATAL_FAILURE(Encode(tokenizer, "Once upon a time", &prompt));
  ASSERT_EQ(prompt, expected_input);
  ASSERT_NO_FATAL_FAILURE(Generate(row, prompt, output_count, &first));
  EXPECT_EQ(first, expected_output);
  std::vector<uint8_t> first_kv, other_kv, replay_kv;
  ASSERT_NO_FATAL_FAILURE(ReadLiveKv(row, &first_kv));

  ASSERT_NO_FATAL_FAILURE(Reset(row));
  ASSERT_NO_FATAL_FAILURE(Encode(tokenizer, "Once upon a hill", &other_prompt));
  ASSERT_EQ(other_prompt.size(), prompt.size());
  ASSERT_NE(other_prompt, prompt);
  ASSERT_NO_FATAL_FAILURE(Generate(row, other_prompt, output_count, &other));
  EXPECT_NE(other, first);
  ASSERT_NO_FATAL_FAILURE(ReadLiveKv(row, &other_kv));
  EXPECT_NE(other_kv, first_kv);
  ASSERT_NO_FATAL_FAILURE(Reset(row));
  ASSERT_NO_FATAL_FAILURE(Generate(row, prompt, output_count, &replay));
  EXPECT_EQ(replay, first);
  ASSERT_NO_FATAL_FAILURE(ReadLiveKv(row, &replay_kv));
  EXPECT_EQ(replay_kv, first_kv);
  std::printf("Exact KV reset replay: %zu live bytes\n", first_kv.size());

  char text[4096];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_tokenizer_decode(
      tokenizer, iree_tokenizer_make_token_id_list(first.data(), first.size()),
      IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
      iree_make_mutable_string_view(text, sizeof(text)),
      iree_allocator_system(), &length));
  std::printf("Loom greedy IDs:");
  for (const int32_t id : first)
    std::printf(" %d", id);
  std::printf("\n");
  std::ofstream output(completion, std::ios::binary);
  ASSERT_TRUE(output.write(text, length));
  output.close();
  ASSERT_TRUE(output);
}

} // namespace
