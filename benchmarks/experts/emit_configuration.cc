// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/testing/gptoss_fixture.h"
#include "lib/loomify/testing/publication_fixture.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  auto catalog = hrx::loomify_gguf::testing::gptoss::Catalog();
  const std::set<std::string> roles = {
      "post_attention_norm.weight", "ffn_gate_inp.weight",
      "ffn_gate_inp.bias",          "ffn_gate_exps.weight",
      "ffn_up_exps.weight",         "ffn_down_exps.weight",
      "ffn_gate_exps.bias",         "ffn_up_exps.bias",
      "ffn_down_exps.bias"};
  // Preserve actual model facts while putting the exercised synthetic layer's
  // parameters first. No checkpoint bytes are loaded or shipped.
  const auto selected = [&](const auto &tensor) {
    return tensor.name.rfind("blk.0.", 0) == 0 &&
           roles.count(tensor.name.substr(6));
  };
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
  if (used > 536870912u)
    return 1;
  hrx::model::ModelDescriptor descriptor;
  hrx::loomify_gguf::ConfigurationFacts configuration;
  std::string error;
  if (!hrx::model::LoadModelDescriptor(catalog, &descriptor, &error) ||
      !hrx::loomify_gguf::DeriveConfiguration(
          descriptor, "constructed-ffn-fixture", {64, 256}, &configuration,
          &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  std::ofstream output(argv[1]);
  output << hrx::loomify_gguf::testing::StopFacts({199999, 200012, 200002})
         << configuration.source
         << "config.def @gpt-oss.publication.end_text_id = 199999 : i32\n"
            "config.def @gpt-oss.publication.end_message_id = 200012 : i32\n"
            "config.def @gpt-oss.publication.end_turn_id = 200002 : i32\n";
  return output ? 0 : 1;
}
