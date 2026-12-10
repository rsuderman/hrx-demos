// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LOOMIFY_TESTING_SPLIT_GGUF_FIXTURE_H_
#define HRX_SOLUTIONS_LOOMIFY_TESTING_SPLIT_GGUF_FIXTURE_H_
#include "lib/loomify/testing/qwen3_fixture.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
namespace hrx::loomify_gguf::testing {
inline void SplitNumber(std::string &s, uint64_t n, unsigned bytes) {
  for (unsigned i = 0; i < bytes; ++i)
    s += char(n >> (8 * i));
}
inline void SplitString(std::string &s, const std::string &value) {
  SplitNumber(s, value.size(), 8);
  s += value;
}
inline void SplitInteger(std::string &s, const std::string &key, uint64_t n) {
  SplitString(s, key);
  SplitNumber(s, 10, 4);
  SplitNumber(s, n, 8);
}
// Tiny headers and sparse synthetic payloads. Only independent marker floats
// are written; real checkpoint bytes are never copied into a fixture.
inline bool
WriteSplitMembers(const std::string &metadata, uint64_t fields,
                  const std::vector<model::TensorRecord> &tensors,
                  unsigned count, const std::filesystem::path &directory,
                  std::vector<std::string> *paths,
                  std::vector<std::pair<std::string, float>> *markers) {
  paths->clear();
  markers->clear();
  std::filesystem::create_directories(directory);
  for (unsigned member = 0; member < count; ++member) {
    std::string header = "GGUF";
    SplitNumber(header, 3, 4);
    SplitNumber(header, (tensors.size() + count - 1 - member) / count, 8);
    SplitNumber(header, (member ? 0 : fields) + 3, 8);
    if (!member)
      header += metadata;
    SplitInteger(header, "split.no", member);
    SplitInteger(header, "split.count", count);
    SplitInteger(header, "split.tensors.count", tensors.size());
    uint64_t end = 0, marker_offset = 0;
    std::string marker_name;
    for (size_t i = member; i < tensors.size(); i += count) {
      const auto &t = tensors[i];
      SplitString(header, t.name);
      SplitNumber(header, t.rank, 4);
      for (unsigned d = 0; d < t.rank; ++d)
        SplitNumber(header, t.normalized_extents[d], 8);
      SplitNumber(header, t.storage_type, 4);
      SplitNumber(header, end, 8);
      if (marker_name.empty() && t.storage_type == 0) {
        marker_name = t.name;
        marker_offset = end;
      }
      end = (end + t.byte_size + 31) / 32 * 32;
    }
    header.resize((header.size() + 31) / 32 * 32, '\0');
    const auto path = directory / ("part" + std::to_string(member) + ".gguf");
    std::ofstream out(path, std::ios::binary);
    out.write(header.data(), header.size());
    const float marker = 1.25f + member;
    if (!marker_name.empty()) {
      out.seekp(header.size() + marker_offset);
      out.write(reinterpret_cast<const char *>(&marker), sizeof(marker));
    }
    out.close();
    if (!out)
      return false;
    std::error_code ec;
    std::filesystem::resize_file(path, header.size() + end, ec);
    if (ec)
      return false;
    paths->push_back(path.string());
    markers->emplace_back(marker_name, marker);
  }
  return true;
}
inline bool TinySplitGguf(const std::filesystem::path &directory,
                          unsigned count, std::vector<std::string> *paths,
                          std::vector<std::pair<std::string, float>> *markers) {
  auto model = Qwen3ModelFacts(256, 1);
  model.vocabulary_size = 256;
  for (auto &binding : model.globals)
    if (binding.tensor.rank == 2) {
      auto &t = binding.tensor;
      t.normalized_extents[1] = 256;
      model::EncodedTensorByteSize(t.storage_type, 256, 256, &t.byte_size);
    }
  std::map<std::string, model::TensorRecord> unique;
  for (const auto &binding : model.globals)
    unique.emplace(binding.tensor.name, binding.tensor);
  for (const auto &layer : model.layers)
    for (const auto &binding : layer.tensors)
      unique.emplace(binding.tensor.name, binding.tensor);
  std::vector<model::TensorRecord> tensors;
  for (const auto &item : unique)
    tensors.push_back(item.second);
  std::string metadata;
  SplitString(metadata, "general.architecture");
  SplitNumber(metadata, 8, 4);
  SplitString(metadata, "qwen3");
  unsigned fields = 1;
  for (const auto &entry : std::vector<std::pair<std::string, uint64_t>>{
           {"qwen3.block_count", 1},
           {"qwen3.embedding_length", 256},
           {"qwen3.context_length", 40960},
           {"qwen3.feed_forward_length", 3072},
           {"qwen3.attention.head_count", 16},
           {"qwen3.attention.head_count_kv", 8},
           {"qwen3.attention.key_length", 128},
           {"qwen3.attention.value_length", 128},
           {"qwen3.vocab_size", 256},
           {"tokenizer.ggml.eos_token_id", 1}}) {
    SplitInteger(metadata, entry.first, entry.second);
    ++fields;
  }
  SplitString(metadata, "qwen3.attention.layer_norm_rms_epsilon");
  SplitNumber(metadata, 6, 4);
  float epsilon = 1e-6f;
  uint32_t bits;
  std::memcpy(&bits, &epsilon, sizeof(bits));
  SplitNumber(metadata, bits, 4);
  ++fields;
  SplitString(metadata, "tokenizer.ggml.tokens");
  SplitNumber(metadata, 9, 4);
  SplitNumber(metadata, 8, 4);
  SplitNumber(metadata, 256, 8);
  for (unsigned i = 0; i < 256; ++i)
    SplitString(metadata, i == 0   ? "<|endoftext|>"
                          : i == 1 ? "<|im_end|>"
                                   : "piece" + std::to_string(i));
  ++fields;
  return WriteSplitMembers(metadata, fields, tensors, count, directory, paths,
                           markers);
}
inline bool SplitExistingGguf(
    const std::string &asset, const std::filesystem::path &directory,
    unsigned count, std::vector<std::string> *paths,
    std::vector<std::pair<std::string, float>> *markers, std::string *error) {
  std::unique_ptr<FILE, decltype(&std::fclose)> file(
      std::fopen(asset.c_str(), "rb"), &std::fclose);
  model::GgufCatalog catalog;
  if (!file || std::setvbuf(file.get(), nullptr, _IONBF, 0) ||
      !model::ReadGgufCatalog(file.get(), &catalog, error))
    return false;
  uint64_t table_bytes = 0;
  for (const auto &t : catalog.tensors)
    table_bytes += 8 + t.name.size() + 4 + t.rank * 8 + 4 + 8;
  const auto metadata_bytes = catalog.header_end - table_bytes - 24;
  std::string metadata(metadata_bytes, '\0');
  if (fseeko(file.get(), 24, SEEK_SET) ||
      std::fread(metadata.data(), 1, metadata.size(), file.get()) !=
          metadata.size())
    return false;
  return WriteSplitMembers(metadata, catalog.metadata.size(), catalog.tensors,
                           count, directory, paths, markers);
}
} // namespace hrx::loomify_gguf::testing
#endif
