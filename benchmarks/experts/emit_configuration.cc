// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "lib/loomify/testing/gemma4_fixture.h"
#include "lib/loomify/testing/gptoss_fixture.h"
#include "lib/loomify/testing/publication_fixture.h"
#include "lib/loomify/testing/qwen3moe_fixture.h"
#include "lib/loomify/testing/mellum_fixture.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  const std::string profile = argv[1];
  const bool gpt = profile == "gptoss";
  const bool qwen = profile == "qwen3moe";
  const bool mellum = profile == "mellum";
  const bool swiglu = qwen || mellum;
  auto catalog = qwen     ? hrx::loomify_gguf::testing::qwen3moe::Catalog(2)
                 : mellum ? hrx::loomify_gguf::testing::mellum::Catalog(3)
                 : gpt    ? hrx::loomify_gguf::testing::gptoss::Catalog()
                          : hrx::loomify_gguf::testing::Gemma4Catalog();
  const std::string prefix = qwen                     ? "blk.1."
                             : mellum                 ? "blk.2."
                             : profile == "gemma4_q5" ? "blk.3."
                                                      : "blk.0.";
  // Retain actual catalog facts, with compact synthetic FFN storage. No model
  // bytes are loaded; unused tensors follow the selected layer's FFN
  // parameters.
  const std::set<std::string> roles = {"post_attention_norm.weight",
                                       "ffn_norm.weight",
                                       "post_ffw_norm.weight",
                                       "ffn_gate.weight",
                                       "ffn_up.weight",
                                       "ffn_down.weight",
                                       "pre_ffw_norm_2.weight",
                                       "ffn_gate_inp.scale",
                                       "ffn_gate_inp.weight",
                                       "ffn_gate_inp.bias",
                                       "ffn_down_exps.scale",
                                       "ffn_gate_up_exps.weight",
                                       "ffn_gate_exps.weight",
                                       "ffn_up_exps.weight",
                                       "ffn_down_exps.weight",
                                       "ffn_gate_exps.bias",
                                       "ffn_up_exps.bias",
                                       "ffn_down_exps.bias",
                                       "post_ffw_norm_1.weight",
                                       "post_ffw_norm_2.weight"};
  const auto selected = [&](const auto &tensor) {
    return tensor.name.rfind(prefix, 0) == 0 &&
           roles.count(tensor.name.substr(prefix.size()));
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
  if (used > ((gpt || swiglu) ? 536870912u : 805306368u))
    return 1;
  hrx::model::ModelDescriptor descriptor;
  hrx::loomify_gguf::ConfigurationFacts configuration;
  std::string error;
  if (!hrx::model::LoadModelDescriptor(catalog, &descriptor, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  if (!gpt && !swiglu)
    descriptor.rope.proportional_pairs = 64;
  if (!hrx::loomify_gguf::DeriveConfiguration(
          descriptor, "constructed-ffn-fixture",
          {swiglu ? 256u : 64u, swiglu ? 512u : 256u}, &configuration,
          &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  std::ofstream output(argv[2]);
  output << (swiglu ? hrx::loomify_gguf::testing::StopFacts({2, 4})
                    : hrx::loomify_gguf::testing::StopFacts(
                          {199999, 200012, 200002}))
         << configuration.source;
  if (swiglu) {
    const std::string family = qwen ? "qwen3moe" : "mellum";
    output << "config.def @" << family << ".publication.end_text_id = 2 : i32\n"
           << "config.def @" << family
           << ".publication.end_turn_id = 4 : i32\n";
  }
  if (gpt)
    output << "config.def @gpt-oss.publication.end_text_id = 199999 : i32\n"
              "config.def @gpt-oss.publication.end_message_id = 200012 : i32\n"
              "config.def @gpt-oss.publication.end_turn_id = 200002 : i32\n";
  return output ? 0 : 1;
}
