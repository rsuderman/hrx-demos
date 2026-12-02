// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/testing/gemma3_fixture.h"
#include "lib/loomify/testing/spark2_5_fixture.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  const std::string family = argv[1];
  if (family != "gemma3" && family != "spark2_5")
    return 1;
  auto catalog = family == "gemma3"
                     ? hrx::loomify_gguf::testing::gemma3::Catalog()
                     : hrx::loomify_gguf::testing::Spark25Catalog(2560, 3);
  const std::set<std::string> suffixes = {
      "attn_q.weight",      "attn_k.weight",      "attn_v.weight",
      "attn_qkv.weight",    "attn_gate.weight",   "attn_output.weight",
      "attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight"};
  const auto selected = [&](const auto &tensor) {
    const auto dot = tensor.name.find('.', 4);
    const bool layer = family == "gemma3"
                           ? tensor.name.rfind("blk.1.", 0) == 0 ||
                                 tensor.name.rfind("blk.5.", 0) == 0
                           : tensor.name.rfind("blk.1.", 0) == 0 ||
                                 tensor.name.rfind("blk.2.", 0) == 0;
    return layer && dot != std::string::npos &&
           suffixes.count(tensor.name.substr(dot + 1));
  };
  // Retain the actual hidden/head geometries with a bounded layer subset.
  // Sparse BF16/Q8 coefficients keep unchanged projections tractable.
  for (auto &tensor : catalog.tensors) {
    if (selected(tensor) &&
        tensor.name.find("norm.weight") == std::string::npos &&
        tensor.name.find("attn_gate.weight") == std::string::npos) {
      tensor.storage_type = family == "gemma3" ? 30 : 8;
      if (!hrx::model::EncodedTensorByteSize(
              tensor.storage_type, tensor.normalized_extents[0],
              tensor.normalized_extents[1], &tensor.byte_size))
        return 1;
    }
  }
  const auto end = std::stable_partition(catalog.tensors.begin(),
                                         catalog.tensors.end(), selected);
  uint64_t next = 4096, used = next;
  for (auto it = catalog.tensors.begin(); it != catalog.tensors.end(); ++it) {
    if (it == end)
      used = next;
    it->absolute_offset = next;
    next += (it->byte_size + 255) / 256 * 256;
  }
  catalog.file_size = next;
  if (used > 67108864u)
    return 1;
  hrx::model::ModelDescriptor descriptor;
  hrx::loomify_gguf::ConfigurationFacts facts;
  std::string error;
  if (!hrx::model::LoadModelDescriptor(catalog, &descriptor, &error) ||
      !hrx::loomify_gguf::DeriveConfiguration(descriptor,
                                              "constructed-attention-fixture",
                                              {17, 640}, &facts, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  // These are valid borrowed numerical packet offsets, independent of a Serve
  // arena. Exercise a nonzero page-map origin at the actual command boundary.
  const std::string config_prefix = family == "spark2_5" ? "loomify" : family;
  const auto key = "config.def @" + config_prefix + ".attention.map_origin = ";
  const auto start = facts.source.find(key);
  if (start == std::string::npos)
    return 1;
  const auto stop = facts.source.find(" : offset", start);
  facts.source.replace(start + key.size(), stop - start - key.size(), "16");
  std::ofstream output(argv[2]);
  output << facts.source;
  return output ? 0 : 1;
}
