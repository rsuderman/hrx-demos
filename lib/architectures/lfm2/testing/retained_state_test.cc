// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
// Manual actual-package regression. The caller supplies an exported T128/C512
// LFM2-1.2B package and owns the shared GPU lock. No model download occurs.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "iree/testing/gtest.h"
#include "loom/runtime/testing/application.h"
#include "loom/runtime/testing/device.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/schedule.h"
#include "loom/serve/testing/model.h"

namespace {
bool Ok(iree_status_t status) {
  if (iree_status_is_ok(status))
    return true;
  iree_status_fprint(stderr, status);
  iree_status_ignore(status);
  return false;
}

struct Model {
  loom_serve_text_model_t *value = nullptr;
  ~Model() { EXPECT_TRUE(Ok(loom_serve_text_model_free(value))); }
};

void Prefill(loom_serve_text_model_t *model,
             const std::vector<int32_t> &tokens) {
  const auto *shapes = loom_serve_text_model_shapes(model);
  const auto count = loom_serve_text_model_shape_count(model);
  size_t shape = 0;
  while (shape < count && shapes[shape].token_capacity < tokens.size())
    ++shape;
  ASSERT_LT(shape, count);
  loom_serve_text_span_t span{};
  span.token_count = tokens.size();
  span.token_ids = tokens.data();
  span.flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT;
  span.input_offset =
      loom_serve_text_row_position(loom_serve_text_model_row(model, 0));
  ASSERT_TRUE(Ok(loom_serve_text_model_epoch(model, shape, 1, &span)));
}

void ReadHistory(loom_serve_text_model_t *model, std::vector<uint8_t> *bytes) {
  auto *history = model->state.rows[0]->buffers[TEXT_RECURRENT];
  ASSERT_TRUE(history);
  ASSERT_EQ(iree_hal_buffer_byte_length(history), 163840u);
  bytes->resize(163840);
  iree_hal_transfer_operation_t download{};
  download.type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD;
  download.download.source_buffer = history;
  download.download.target = bytes->data();
  download.download.length = bytes->size();
  uint64_t completion = 0;
  ASSERT_TRUE(Ok(loom_runtime_execution_feedback(model->execution, 1, &download,
                                                 &completion)));
  ASSERT_TRUE(
      Ok(loom_runtime_execution_feedback_wait(model->execution, completion)));
}

TEST(Lfm2RetainedState, ElasticHistorySurvivesAppendTrimAndReset) {
  const char *path = std::getenv("LFM2_RETAINED_MODEL");
  ASSERT_TRUE(path && *path)
      << "Supply an exported LFM2-1.2B T128/C512 package";
  loom_serve::testing::ModelDocument document;
  ASSERT_TRUE(Ok(document.Load(path)));
  const auto &config = document.value();
  ASSERT_EQ(config.text.prefill_capacity, 128u);
  ASSERT_EQ(config.text.context_capacity, 512u);
  ASSERT_EQ(config.text.rows, 1u);
  auto application_options = loom_runtime_test_application_options_default();
  ASSERT_EQ(application_options.backing, LOOM_RUNTIME_POOL_BACKING_ELASTIC);
  loom_runtime_test_application_t *application = nullptr;
  ASSERT_TRUE(Ok(loom_runtime_test_application_acquire(
      &application_options, iree_allocator_system(), &application)));
  auto *device = loom_runtime_test_application_device_at(application, 0);
  auto *group = loom_runtime_test_application_device_group(application);
  auto *elastic = loom_runtime_device_group_pool_at(group, 0);
  loom_runtime_pool_options_t fixed_options{};
  loom_runtime_pool_binding_t binding{};
  binding.name = IREE_SV("fixed-reference");
  binding.device_mask = 1;
  loom_runtime_pool_t *fixed = nullptr;
  ASSERT_TRUE(Ok(loom_runtime_device_group_create_pool(
      group, binding, &fixed_options, &fixed)));
  std::vector<loom_serve_packing_shape_t> shapes(
      loom_serve_text_default_shapes(128, nullptr));
  loom_serve_text_default_shapes(128, shapes.data());
  loom_serve_text_options_t options{};
  options.mode = LOOM_SERVE_TEXT_MODE_GENERATE;
  options.sources = config.sources;
  options.prefill_capacity = 128;
  options.context_capacity = 512;
  options.row_count = 1;
  options.pool_capacity = 512;
  options.epoch_count = shapes.size();
  options.epoch_shapes = shapes.data();
  options.weights_path = config.text.weights;
  options.tokenizer_path = config.text.tokenizer;
  options.options = config.options;
  options.kernel_sanitizer.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS;
  options.kernel_sanitizer.structure_size = sizeof(loomc_sanitizer_options_t);
  Model reference, subject;
  ASSERT_TRUE(Ok(loom_serve_text_model_allocate(
      device, fixed, &options, iree_allocator_system(), &reference.value)));
  ASSERT_TRUE(Ok(loom_serve_text_model_allocate(
      device, elastic, &options, iree_allocator_system(), &subject.value)));
  ASSERT_EQ(subject.value->state.storage.recurrent.origin, 1536u);
  ASSERT_EQ(subject.value->state.storage.recurrent.length, 163840u);
  ASSERT_EQ(subject.value->state.storage.recurrent.capacity, 1u);
  ASSERT_TRUE(subject.value->state.memory.buffers[1]);
  ASSERT_FALSE(reference.value->state.memory.buffers[1]);

  // Original-tokenizer IDs from the retained counting prompt. Direction and
  // token identity vary; comparing retained bytes makes the test sensitive to
  // lost/stale history even when greedy predictions happen to be identical.
  const std::vector<int32_t> first{9203, 34446, 988,  1235,
                                   521,  4862,  1697, 5743};
  const std::vector<int32_t> second{523, 730, 526, 521, 730,
                                    527, 521, 730, 528, 521};
  std::vector<uint8_t> expected, actual, initial;
  ASSERT_NO_FATAL_FAILURE(Prefill(reference.value, first));
  ASSERT_NO_FATAL_FAILURE(Prefill(subject.value, first));
  ASSERT_NO_FATAL_FAILURE(ReadHistory(reference.value, &expected));
  ASSERT_NO_FATAL_FAILURE(ReadHistory(subject.value, &initial));
  ASSERT_EQ(initial, expected);
  ASSERT_TRUE(std::any_of(initial.begin(), initial.end(),
                          [](uint8_t value) { return value != 0; }));

  loom_serve_text_trim_result_t trimmed{};
  ASSERT_TRUE(Ok(loom_serve_text_model_trim(subject.value, &trimmed)));
  ASSERT_NO_FATAL_FAILURE(ReadHistory(subject.value, &actual));
  ASSERT_EQ(actual, initial) << "trim must retain live convolution history";
  ASSERT_NO_FATAL_FAILURE(Prefill(reference.value, second));
  ASSERT_NO_FATAL_FAILURE(Prefill(subject.value, second));
  ASSERT_NO_FATAL_FAILURE(ReadHistory(reference.value, &expected));
  ASSERT_NO_FATAL_FAILURE(ReadHistory(subject.value, &actual));
  ASSERT_EQ(actual, expected);
  ASSERT_NE(actual, initial) << "append must change real retained state";
  ASSERT_EQ(
      loom_serve_text_row_position(loom_serve_text_model_row(subject.value, 0)),
      first.size() + second.size());
  ASSERT_EQ(
      loom_serve_text_row_token(loom_serve_text_model_row(subject.value, 0)),
      loom_serve_text_row_token(loom_serve_text_model_row(reference.value, 0)));

  ASSERT_TRUE(Ok(
      loom_serve_text_row_reset(loom_serve_text_model_row(subject.value, 0))));
  ASSERT_TRUE(Ok(loom_serve_text_model_trim(subject.value, &trimmed)));
  ASSERT_NO_FATAL_FAILURE(Prefill(subject.value, first));
  ASSERT_NO_FATAL_FAILURE(ReadHistory(subject.value, &actual));
  ASSERT_EQ(actual, initial)
      << "reset and regrowth must reproduce the fresh state";
}
} // namespace
