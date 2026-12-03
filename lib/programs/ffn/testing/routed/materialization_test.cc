// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
// Public expert composition contract through the ordinary native product
// linker.
#include "lib/loomify/linking.h"
#include "loomc/module.h"
#include "lib/loomify/testing/prepared_linker_fixture.h"
#include "loomc/source.h"
#include "loomc/status.h"
#include "gtest/gtest.h"
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {
std::unique_ptr<hrx::loomify_gguf::PreparedNumericalLinker> linker;

template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Message(loomc_status_t status) {
  const auto message = loomc_status_message(status);
  std::string text(message.data ? message.data : "", message.size);
  loomc_status_free(status);
  return text;
}
std::string Runfile(const std::string &relative) {
  const char *directory = std::getenv("TEST_SRCDIR");
  const char *workspace = std::getenv("TEST_WORKSPACE");
  return std::string(directory ? directory : ".") + "/" +
         (workspace ? workspace : "_main") + "/" + relative;
}
struct Case {
  std::string name;
  int capacity = 1;
  int gate_tag = 12;
  int up_tag = 12;
  int down_tag = 12;
  int64_t gate_bytes = 113246208;
  int64_t up_bytes = 113246208;
  int64_t down_bytes = 113246208;
  bool expected = true;
  bool bad_router_shape = false;
  bool bad_gate_rank = false;
  bool matmul = false;
  int width = 768;
  int columns = 2048;
  int experts = 128;
  int assignments_per_token = 8;
  int input_repeat = 1;
  int hidden = 2048;
  int expert_width = 768;
  int topk = 8;
  bool selected = false;
  int assignment_delta = 0;
  bool seeded = false;
  bool residual = false;
  bool small_matmul = false;
  int minimum = 0;
  int expected_grouped = -1;
};
int64_t WeightBytes(int tag) {
  // Independent fixed-profile wire extents: 128 * 2048 * 768 values.
  switch (tag) {
  case 12:
    return 113246208;
  case 13:
  case 6:
    return 138412032;
  case 14:
    return 165150720;
  case 8:
    return 213909504;
  }
  return 0;
}
std::vector<Case> Cases() {
  std::vector<Case> cases = {
      {"q4"},
      {"q6", 17, 12, 12, 14, 113246208, 113246208, 165150720},
      // The former unsupported-Q5 case still rejects its mismatched Q4 extent.
      {"wrong_down_tag_extent", 1, 12, 12, 13, 113246208, 113246208, 113246208,
       false},
      {"wrong_q4_down_extent", 1, 12, 12, 12, 113246208, 113246208, 165150720,
       false},
      {"wrong_q6_down_extent", 1, 12, 12, 14, 113246208, 113246208, 113246208,
       false},
  };
  for (int gate : {12, 13, 14, 8})
    for (int up : {12, 13, 14, 8})
      cases.push_back(
          {"pair_" + std::to_string(gate) + "_" + std::to_string(up), 1, gate,
           up, 12, WeightBytes(gate), WeightBytes(up), WeightBytes(12)});
  for (int down : {12, 13, 14, 8, 6})
    cases.push_back({"down_" + std::to_string(down), 17, 12, 12, down,
                     WeightBytes(12), WeightBytes(12), WeightBytes(down)});
  cases.push_back({"capacity512", 512});
  for (int capacity : {0, 513}) {
    Case c{"capacity_" + std::to_string(capacity), capacity};
    c.expected = false;
    cases.push_back(c);
  }
  for (int role = 0; role != 3; ++role) {
    for (int tag : {12, 13, 14, 8, 6}) {
      // Q5_0 has a valid encoding but is intentionally down-only.
      Case c{"role_" + std::to_string(role) + "_tag_" + std::to_string(tag)};
      int *slot = role == 0 ? &c.gate_tag : role == 1 ? &c.up_tag : &c.down_tag;
      int64_t *bytes = role == 0   ? &c.gate_bytes
                       : role == 1 ? &c.up_bytes
                                   : &c.down_bytes;
      *slot = tag;
      *bytes = WeightBytes(tag);
      if (role != 2 && tag == 6) {
        c.expected = false;
        cases.push_back(c);
        continue;
      }
      for (int delta : {-1, 1}) {
        Case bad = c;
        bad.name += delta < 0 ? "_short" : "_long";
        (role == 0   ? bad.gate_bytes
         : role == 1 ? bad.up_bytes
                     : bad.down_bytes) += delta;
        bad.expected = false;
        cases.push_back(bad);
      }
    }
    for (int tag : {1, 11, 20, 21, 23, 99}) {
      Case c{"unsupported_role_" + std::to_string(role) + "_tag_" +
             std::to_string(tag)};
      (role == 0 ? c.gate_tag : role == 1 ? c.up_tag : c.down_tag) = tag;
      c.expected = false;
      cases.push_back(c);
    }
    Case overflow{"overflow_role_" + std::to_string(role)};
    (role == 0   ? overflow.gate_bytes
     : role == 1 ? overflow.up_bytes
                 : overflow.down_bytes) = INT64_MAX;
    overflow.expected = false;
    cases.push_back(overflow);
  }
  Case router{"wrong_router_shape"};
  router.expected = false;
  router.bad_router_shape = true;
  cases.push_back(router);
  Case rank{"wrong_gate_view_rank"};
  rank.expected = false;
  rank.bad_gate_rank = true;
  cases.push_back(rank);
  for (bool gate : {false, true}) {
    for (int tag : {12, 13, 14, 8, 6}) {
      Case c{"single_" + std::string(gate ? "gate_" : "down_") +
             std::to_string(tag)};
      c.matmul = true;
      c.down_tag = tag;
      c.down_bytes = WeightBytes(tag);
      c.width = gate ? 2048 : 768;
      c.columns = gate ? 768 : 2048;
      c.input_repeat = gate ? 8 : 1;
      c.expected = !gate || tag != 6;
      cases.push_back(c);
    }
  }
  for (const auto &name :
       {"wrong_K", "wrong_N", "wrong_experts", "wrong_assignments_per_token",
        "wrong_input_repeat"}) {
    Case c{name};
    c.matmul = true;
    c.expected = false;
    if (c.name == "wrong_K")
      c.width = 769;
    if (c.name == "wrong_N")
      c.columns = 2049;
    if (c.name == "wrong_experts")
      c.experts = 64;
    if (c.name == "wrong_assignments_per_token")
      c.assignments_per_token = 6;
    if (c.name == "wrong_input_repeat")
      c.input_repeat = 8;
    cases.push_back(c);
  }
  // G1 has a different complete geometry and twice as many router columns.
  // Retain the full original corpus and add factorized static-codec coverage.
  const auto old_cases = cases;
  for (const auto &old : old_cases) {
    if (old.name.rfind("pair_", 0) != 0 && old.name.rfind("down_", 0) != 0)
      continue;
    Case c = old;
    c.name = "g1_" + old.name;
    c.expert_width = 512;
    c.experts = 256;
    c.gate_bytes = WeightBytes(c.gate_tag) / 3 * 4;
    c.up_bytes = WeightBytes(c.up_tag) / 3 * 4;
    c.down_bytes = WeightBytes(c.down_tag) / 3 * 4;
    cases.push_back(c);
  }
  Case g1{"g1_capacity512", 512};
  g1.expert_width = 512;
  g1.experts = 256;
  g1.gate_bytes = g1.up_bytes = g1.down_bytes = 150994944;
  cases.push_back(g1);
  for (const auto &name :
       {"g1_bad_D", "g1_bad_F", "g1_bad_X", "g1_bad_T", "g1_old_extent",
        "g1_short_gate", "g1_long_up", "g1_overflow_down", "g1_bad_router",
        "g1_gate_q5_0"}) {
    Case c = g1;
    c.name = name;
    c.capacity = 1;
    c.expected = false;
    if (c.name == "g1_bad_D")
      c.hidden = 4096;
    if (c.name == "g1_bad_F")
      c.expert_width = 1024;
    if (c.name == "g1_bad_X")
      c.experts = 128;
    if (c.name == "g1_bad_T")
      c.topk = 4;
    if (c.name == "g1_old_extent")
      c.down_bytes = 113246208;
    if (c.name == "g1_short_gate")
      --c.gate_bytes;
    if (c.name == "g1_long_up")
      ++c.up_bytes;
    if (c.name == "g1_overflow_down")
      c.down_bytes = INT64_MAX;
    if (c.name == "g1_bad_router")
      c.bad_router_shape = true;
    if (c.name == "g1_gate_q5_0") {
      c.gate_tag = 6;
      c.gate_bytes = 184549376;
    }
    cases.push_back(c);
  }
  for (bool gate : {false, true}) {
    for (int tag : {12, 13, 14, 8, 6}) {
      Case c = g1;
      c.name = "g1_single_" + std::string(gate ? "gate_" : "down_") +
               std::to_string(tag);
      c.capacity = 1;
      c.matmul = true;
      c.down_tag = tag;
      c.down_bytes = WeightBytes(tag) / 3 * 4;
      c.width = gate ? 2048 : 512;
      c.columns = gate ? 512 : 2048;
      c.input_repeat = gate ? 8 : 1;
      c.expected = !gate || tag != 6;
      cases.push_back(c);
    }
  }
  // G2a couples all Mellum dimensions; K896 down admits32-value formats only.
  auto g2bytes = [](int tag) -> int64_t {
    switch (tag) {
    case 12:
      return 74317824;
    case 13:
    case 6:
      return 90832896;
    case 14:
      return 108380160;
    case 8:
      return 140378112;
    }
    return 0;
  };
  Case g2{"g2a"};
  g2.hidden = 2304;
  g2.expert_width = 896;
  g2.experts = 64;
  g2.down_tag = 8;
  g2.gate_bytes = g2.up_bytes = g2bytes(12);
  g2.down_bytes = g2bytes(8);
  for (int gate : {12, 13, 14, 8})
    for (int up : {12, 13, 14, 8}) {
      Case c = g2;
      c.name = "g2a_pair_" + std::to_string(gate) + "_" + std::to_string(up);
      c.gate_tag = gate;
      c.up_tag = up;
      c.gate_bytes = g2bytes(gate);
      c.up_bytes = g2bytes(up);
      cases.push_back(c);
    }
  for (int capacity : {1, 17, 512})
    for (int down : {8, 6}) {
      Case c = g2;
      c.name =
          "g2a_c" + std::to_string(capacity) + "_down" + std::to_string(down);
      c.capacity = capacity;
      c.down_tag = down;
      c.down_bytes = g2bytes(down);
      cases.push_back(c);
    }
  for (int role = 0; role < 3; ++role)
    for (int delta : {-1, 1}) {
      Case c = g2;
      c.name =
          "g2a_extent_" + std::to_string(role) + "_" + std::to_string(delta);
      c.expected = false;
      (role == 0   ? c.gate_bytes
       : role == 1 ? c.up_bytes
                   : c.down_bytes) += delta;
      cases.push_back(c);
    }
  for (int tag : {12, 13, 14}) {
    Case c = g2;
    c.name = "g2a_reject_misaligned_down_" + std::to_string(tag);
    c.down_tag = tag;
    c.down_bytes = int64_t(64) * 2304 * 3 *
                   (tag == 12   ? 144
                    : tag == 13 ? 176
                                : 210);
    c.expected = false;
    cases.push_back(c);
  }
  for (int change = 0; change < 7; ++change) {
    Case c = g2;
    c.name = "g2a_bad_profile_" + std::to_string(change);
    c.expected = false;
    if (change == 0)
      c.hidden = 2048;
    if (change == 1)
      c.expert_width = 768;
    if (change == 2)
      c.experts = 128;
    if (change == 3)
      c.topk = 4;
    if (change == 4)
      c.bad_router_shape = true;
    if (change == 5)
      c.down_bytes = INT64_MAX;
    if (change == 6)
      c.gate_tag = 6;
    cases.push_back(c);
  }
  for (bool gate : {false, true})
    for (int tag : {12, 13, 14, 8, 6}) {
      Case c = g2;
      c.name = "g2a_single_" + std::string(gate ? "gate_" : "down_") +
               std::to_string(tag);
      c.matmul = true;
      c.width = gate ? 2304 : 896;
      c.columns = gate ? 896 : 2304;
      c.down_tag = tag;
      c.down_bytes = g2bytes(tag);
      c.input_repeat = gate ? 8 : 1;
      c.expected = gate ? tag != 6 : (tag == 8 || tag == 6);
      cases.push_back(c);
    }
  // G2b selected packets admit fanout4/6 without changing routing policy.
  for (int top : {4, 6}) {
    Case profile{"g2b_top" + std::to_string(top)};
    profile.selected = true;
    profile.topk = profile.assignments_per_token = top;
    profile.experts = top == 4 ? 64 : 256;
    profile.expert_width = top == 4 ? 1536 : 512;
    auto bytes = [top](int tag) -> int64_t {
      if (top == 4)
        return WeightBytes(tag); // Same value count as old128/F768.
      switch (tag) {
      case 12:
        return 150994944;
      case 13:
      case 6:
        return 184549376;
      case 14:
        return 220200960;
      case 8:
        return 285212672;
      }
      return 0;
    };
    profile.gate_bytes = profile.up_bytes = profile.down_bytes = bytes(12);
    for (int capacity : {1, 17, 512}) {
      for (int gate : {12, 13, 14, 8})
        for (int up : {12, 13, 14, 8}) {
          // Sweep ordered codec roles once. The end capacities still exercise
          // both the same-codec and mixed-codec policy.
          if (capacity != 17 && !(gate == 12 && (up == 12 || up == 14)))
            continue;
          Case c = profile;
          c.capacity = capacity;
          c.name += "_c" + std::to_string(capacity) + "_pair" +
                    std::to_string(gate) + "_" + std::to_string(up);
          c.gate_tag = gate;
          c.up_tag = up;
          c.gate_bytes = bytes(gate);
          c.up_bytes = bytes(up);
          cases.push_back(c);
        }
      for (int down : {12, 13, 14, 8, 6}) {
        if (capacity != 17 && down != 12 && down != 6)
          continue;
        Case c = profile;
        c.capacity = capacity;
        c.down_tag = down;
        c.down_bytes = bytes(down);
        c.name +=
            "_c" + std::to_string(capacity) + "_down" + std::to_string(down);
        cases.push_back(c);
      }
    }
    for (int role = 0; role < 3; ++role) {
      for (int delta : {-1, 1}) {
        Case c = profile;
        c.expected = false;
        c.name +=
            "_extent" + std::to_string(role) + "_" + std::to_string(delta);
        (role == 0   ? c.gate_bytes
         : role == 1 ? c.up_bytes
                     : c.down_bytes) += delta;
        cases.push_back(c);
      }
      Case c = profile;
      c.expected = false;
      c.name += "_overflow" + std::to_string(role);
      (role == 0   ? c.gate_bytes
       : role == 1 ? c.up_bytes
                   : c.down_bytes) = INT64_MAX;
      cases.push_back(c);
    }
    if (top == 6) {
      Case old = profile;
      old.name += "_top8_is_existing_G1";
      old.topk = 8;
      old.assignments_per_token = 8;
      cases.push_back(old);
    }
    for (int change = 0; change < 9; ++change) {
      Case c = profile;
      c.expected = false;
      c.name += "_reject" + std::to_string(change);
      if (change == 0)
        c.hidden += 256;
      if (change == 1)
        c.expert_width += 128;
      if (change == 2)
        c.experts = top == 4 ? 128 : 64;
      if (change == 3)
        c.topk = 5;
      if (change == 4)
        c.capacity = 0;
      if (change == 5)
        c.capacity = 513;
      if (change == 6) {
        c.gate_tag = 6;
        c.gate_bytes = bytes(6);
      }
      if (change == 7)
        c.bad_gate_rank = true;
      if (change == 8)
        c.selected = false; // Cannot call a softmax-T8 entry with this profile.
      cases.push_back(c);
    }
    for (bool gate : {false, true})
      for (int tag : {12, 13, 14, 8, 6}) {
        Case c = profile;
        c.matmul = true;
        c.selected = false;
        c.width = gate ? 2048 : profile.expert_width;
        c.columns = gate ? profile.expert_width : 2048;
        c.input_repeat = gate ? top : 1;
        c.down_tag = tag;
        c.down_bytes = bytes(tag);
        c.expected = !gate || tag != 6;
        c.name += gate ? "_single_gate" : "_single_down";
        c.name += std::to_string(tag);
        cases.push_back(c);
        if (c.expected && tag == 12) {
          for (int change = 0; change < 3; ++change) {
            Case bad = c;
            bad.expected = false;
            bad.name += "_bad" + std::to_string(change);
            if (change == 0)
              bad.assignment_delta = 1;
            if (change == 1)
              bad.assignments_per_token = 8;
            if (change == 2)
              bad.input_repeat = gate ? 1 : top;
            cases.push_back(bad);
          }
        }
      }
  }
  // G2c: complete3072/1024/256/top8; wire sizes are independent constants.
  auto g3bytes = [](int tag) -> int64_t {
    switch (tag) {
    case 12:
      return 452984832;
    case 13:
    case 6:
      return 553648128;
    case 14:
      return 660602880;
    case 8:
      return 855638016;
    }
    return 0;
  };
  Case g3{"g2c"};
  g3.hidden = 3072;
  g3.expert_width = 1024;
  g3.experts = 256;
  g3.gate_bytes = g3.up_bytes = g3.down_bytes = g3bytes(12);
  for (int capacity : {1, 17, 512}) {
    for (int gate : {12, 13, 14, 8})
      for (int up : {12, 13, 14, 8}) {
        // Sweep ordered codec roles once. The end capacities still exercise
        // both the same-codec and mixed-codec policy.
        if (capacity != 17 && !(gate == 12 && (up == 12 || up == 14)))
          continue;
        Case c = g3;
        c.capacity = capacity;
        c.name += "_c" + std::to_string(capacity) + "_pair" +
                  std::to_string(gate) + "_" + std::to_string(up);
        c.gate_tag = gate;
        c.up_tag = up;
        c.gate_bytes = g3bytes(gate);
        c.up_bytes = g3bytes(up);
        cases.push_back(c);
      }
    for (int down : {12, 13, 14, 8, 6}) {
      if (capacity != 17 && down != 12 && down != 6)
        continue;
      Case c = g3;
      c.capacity = capacity;
      c.down_tag = down;
      c.down_bytes = g3bytes(down);
      c.name +=
          "_c" + std::to_string(capacity) + "_down" + std::to_string(down);
      cases.push_back(c);
    }
  }
  for (int role = 0; role < 3; ++role)
    for (int delta : {-1, 1}) {
      Case c = g3;
      c.expected = false;
      c.name += "_extent" + std::to_string(role) + "_" + std::to_string(delta);
      (role == 0   ? c.gate_bytes
       : role == 1 ? c.up_bytes
                   : c.down_bytes) += delta;
      cases.push_back(c);
    }
  for (int change = 0; change < 10; ++change) {
    Case c = g3;
    c.expected = false;
    c.name += "_reject" + std::to_string(change);
    if (change == 0) {
      c.hidden = 2560;
      c.gate_bytes = c.up_bytes = c.down_bytes = 377487360;
    }
    if (change == 1) {
      c.hidden = 2816;
      c.gate_bytes = c.up_bytes = c.down_bytes = 415236096;
    }
    if (change == 2) {
      c.hidden = 2048;
      c.gate_bytes = c.up_bytes = c.down_bytes = 301989888;
    }
    if (change == 3) {
      c.expert_width = 512;
      c.gate_bytes = c.up_bytes = c.down_bytes = 226492416;
    }
    if (change == 4) {
      c.experts = 128;
      c.gate_bytes = c.up_bytes = c.down_bytes = 226492416;
    }
    if (change == 5) {
      c.topk = 6;
      c.selected = true;
    }
    if (change == 6)
      c.capacity = 0;
    if (change == 7)
      c.capacity = 513;
    if (change == 8)
      c.gate_bytes = INT64_MAX;
    if (change == 9) {
      c.gate_tag = 6;
      c.gate_bytes = g3bytes(6);
    }
    // Cross-checkpoint E2048/F1024 and E3072/F512 use supported kernels.
    // Structural contracts also admit intermediate D, expert counts and top6.
    if (change >= 0 && change <= 5) {
      c.expected = true;
      c.name = "g2c_capability_cross_shape_" + std::to_string(change);
    }
    cases.push_back(c);
  }
  // The stored MTP tail has Q4_0 (same byte size as Q4_K here), not an
  // ordinary expert role. Physical catalog support must not admit that codec.
  for (int role = 0; role < 3; ++role) {
    Case c = g3;
    c.name += "_auxiliary_codec" + std::to_string(role);
    c.expected = false;
    (role == 0 ? c.gate_tag : role == 1 ? c.up_tag : c.down_tag) = 2;
    cases.push_back(c);
  }
  Case g3router = g3;
  g3router.name += "_wrongrouter";
  g3router.bad_router_shape = true;
  g3router.expected = false;
  cases.push_back(g3router);
  for (bool gate : {false, true})
    for (int tag : {12, 13, 14, 8, 6}) {
      Case c = g3;
      c.matmul = true;
      c.width = gate ? 3072 : 1024;
      c.columns = gate ? 1024 : 3072;
      c.down_tag = tag;
      c.down_bytes = g3bytes(tag);
      c.input_repeat = gate ? 8 : 1;
      c.expected = !gate || tag != 6;
      c.name += gate ? "_single_gate" : "_single_down";
      c.name += std::to_string(tag);
      cases.push_back(c);
    }
  Case seeded{"seeded_top6"};
  seeded.selected = seeded.seeded = true;
  seeded.experts = 256;
  seeded.topk = 6;
  seeded.expert_width = 512;
  seeded.gate_bytes = seeded.up_bytes = seeded.down_bytes = 150994944;
  for (int capacity : {1, 17}) {
    auto c = seeded;
    c.capacity = capacity;
    c.name += "_c" + std::to_string(capacity);
    cases.push_back(c);
  }
  for (int change = 0; change < 5; ++change) {
    auto c = seeded;
    c.name += "_bad" + std::to_string(change);
    c.expected = false;
    if (change == 0)
      c.capacity = 0;
    if (change == 1)
      c.capacity = 513;
    if (change == 2)
      c.gate_bytes += 1;
    if (change == 3)
      c.gate_tag = 6;
    if (change == 4)
      c.topk = 5;
    cases.push_back(c);
  }
  for (int capacity : {1, 8, 17}) {
    for (int down : {12, 14}) {
      Case c{"residual_c" + std::to_string(capacity) + "_q" +
                 std::to_string(down),
             capacity};
      c.residual = true;
      c.down_tag = down;
      c.down_bytes = WeightBytes(down);
      cases.push_back(c);
    }
  }
  // New geometry is admitted by operation facts, with independent wire
  // products.
  Case structural;
  structural.name = "structural_2560_768_192_top6";
  structural.selected = true;
  structural.hidden = 2560;
  structural.expert_width = 768;
  structural.experts = 192;
  structural.topk = 6;
  structural.capacity = 17;
  structural.gate_bytes = structural.up_bytes = structural.down_bytes =
      212336640;
  cases.push_back(structural);
  for (int capacity : {256, 512}) {
    Case raw_domain = structural;
    raw_domain.name = "indexed_only_192_c" + std::to_string(capacity);
    raw_domain.capacity = capacity;
    raw_domain.expected_grouped = 0;
    cases.push_back(raw_domain);
  }
  for (int capacity : {17, 256, 512}) {
    Case policy;
    policy.name = "selected_policy_c" + std::to_string(capacity);
    policy.selected = true;
    policy.capacity = capacity;
    policy.expected_grouped = capacity >= 256;
    cases.push_back(policy);
  }
  Case sparse_density;
  sparse_density.name = "selected_policy_low_assignment_density";
  sparse_density.selected = true;
  sparse_density.capacity = 256;
  sparse_density.experts = 256;
  sparse_density.topk = 4;
  sparse_density.gate_bytes = sparse_density.up_bytes =
      sparse_density.down_bytes = 226492416;
  sparse_density.expected_grouped = 0;
  cases.push_back(sparse_density);
  Case maximum = structural;
  maximum.name = "structural_maximum_byte_products";
  maximum.hidden = 3072;
  maximum.expert_width = 1536;
  maximum.experts = 256;
  maximum.topk = 8;
  maximum.capacity = 512;
  maximum.gate_tag = maximum.up_tag = maximum.down_tag = 8;
  maximum.gate_bytes = maximum.up_bytes = maximum.down_bytes = 1283457024;
  cases.push_back(maximum);
  for (int change = 0; change < 7; ++change) {
    Case bad = structural;
    bad.name = "structural_reject_" + std::to_string(change);
    bad.expected = false;
    if (change == 0)
      bad.hidden = 3328;
    if (change == 1)
      bad.expert_width = 1664;
    if (change == 2)
      bad.experts = 96;
    if (change == 3)
      bad.topk = 5;
    if (change == 4)
      bad.topk = 10;
    if (change == 5)
      --bad.up_bytes;
    if (change == 6)
      bad.capacity = 513;
    cases.push_back(bad);
  }
  for (int minimum : {0, 1, 17, 512, 513}) {
    Case small;
    small.name = "small_matmul_minimum_" + std::to_string(minimum);
    small.matmul = small.small_matmul = true;
    small.capacity = 17;
    small.minimum = minimum;
    small.expected = minimum <= 512;
    cases.push_back(small);
  }
  Case oversized_packet;
  oversized_packet.name = "raw_top4_capacity513_rejected";
  oversized_packet.matmul = true;
  oversized_packet.capacity = 513;
  oversized_packet.topk = oversized_packet.assignments_per_token = 4;
  oversized_packet.expected = false;
  cases.push_back(oversized_packet);
  return cases;
}
constexpr int kGroupCount = 6;
class RoutedMaterializationTest
    : public ::testing::TestWithParam<std::tuple<bool, int>> {};
TEST_P(RoutedMaterializationTest, TypedFirstProfileAndExactExtents) {
  const auto cases = Cases();
  const bool bytecode = std::get<0>(GetParam());
  const auto group = static_cast<size_t>(std::get<1>(GetParam()));
  std::string setup_error;
  if (!linker)
    linker =
        hrx::loomify_gguf::testing::CreatePreparedAmdgpuLinker(&setup_error);
  ASSERT_TRUE(linker) << setup_error;
  loomc_status_t status;
  const size_t stride = bytecode ? kGroupCount : 1;
  for (size_t index = group; index < cases.size(); index += stride) {
    const auto &input = cases[index];
    if (!bytecode && (input.expected_grouped != 1 || !input.expected))
      continue;
    SCOPED_TRACE(input.name);
    SCOPED_TRACE(bytecode);
    const std::string router_shape =
        input.bad_router_shape ? "64x4096xf32"
                               : std::to_string(input.experts) + "x" +
                                     std::to_string(input.hidden) + "xf32";
    const std::string gate_shape =
        input.bad_gate_rank ? "128x884736xi8" : "[%GB]xi8";
    std::ostringstream source;
    const std::string selected =
        input.seeded ? "selected_experts_seeded" : "selected_experts";
    if (input.matmul)
      source
          << "template.decl @llm.experts.indexed_matmul"
          << (input.small_matmul ? "_small" : "")
          << "(%R:index,%K:index,%N:index,%E:index,%A:index,%I:index,%tag:index,%B:index,"
          << (input.small_matmul ? "%minimum:index," : "")
          << "%count:buffer,%ids:buffer,%packed:buffer,%weight:view<[%B]xi8>,%out:buffer)\n";
    else if (input.selected)
      source
          << "template.decl @llm.ffn." << selected
          << "(%C:index,%D:index,%F:index,%X:index,%T:index,%GT:index,%UT:index,%DT:index,%GB:index,%UB:index,%DB:index,%count:buffer,%x:buffer,%ids:buffer,%weights:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%out:buffer"
          << (input.seeded ? ",%seed:buffer" : "") << ")\n";
    else
      source
          << "template.decl @llm.ffn.direct_routed"
          << (input.residual ? "_residual" : "")
          << "(%C:index,%D:index,%F:index,%X:index,%T:index,%GT:index,%UT:index,%DT:index,%GB:index,%UB:index,%DB:index,%count:buffer,%x:buffer,%router:view<[%X]x[%D]xf32>,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%out:buffer)\n";
    source
        << "command.def public @probe.root() launch(%count:buffer,%x:buffer,%router:buffer,%gate:buffer,%up:buffer,%down:buffer,%out:buffer,%ids:buffer,%weights:buffer"
        << (input.seeded ? ",%seed:buffer" : "") << ") {\n"
        << "  %C = index.constant " << input.capacity << " : index\n"
        << "  %D = index.constant " << input.hidden << " : index\n"
        << "  %F = index.constant " << input.expert_width << " : index\n"
        << "  %X = index.constant " << input.experts << " : index\n"
        << "  %T = index.constant " << input.topk << " : index\n"
        << "  %GT = index.constant " << input.gate_tag << " : index\n"
        << "  %UT = index.constant " << input.up_tag << " : index\n"
        << "  %DT = index.constant " << input.down_tag << " : index\n"
        << "  %GB = index.constant " << input.gate_bytes << " : index\n"
        << "  %UB = index.constant " << input.up_bytes << " : index\n"
        << "  %DB = index.constant " << input.down_bytes << " : index\n"
        << "  %origin = index.constant 0 : offset\n"
        << "  %rv = buffer.view %router[%origin] : buffer -> view<"
        << router_shape << ">\n"
        << "  %gv = buffer.view %gate[%origin] : buffer -> view<" << gate_shape
        << ">\n"
        << "  %uv = buffer.view %up[%origin] : buffer -> view<[%UB]xi8>\n"
        << "  %dv = buffer.view %down[%origin] : buffer -> view<[%DB]xi8>\n";
    if (input.matmul) {
      source
          << "  %R = index.constant "
          << input.topk * input.capacity + input.assignment_delta
          << " : index\n"
          << "  %K = index.constant " << input.width << " : index\n"
          << "  %N = index.constant " << input.columns << " : index\n"
          << "  %E = index.constant " << input.experts << " : index\n"
          << "  %A = index.constant " << input.assignments_per_token
          << " : index\n"
          << "  %I = index.constant " << input.input_repeat << " : index\n"
          << "  %minimum = index.constant " << input.minimum << " : index\n"
          << "  template.apply<@llm.experts.indexed_matmul"
          << (input.small_matmul ? "_small" : "")
          << ">(%R,%K,%N,%E,%A,%I,%DT,%DB,"
          << (input.small_matmul ? "%minimum," : "")
          << "%count,%router,%x,%dv,%out) : (index,index,index,index,index,index,index,index,"
          << (input.small_matmul ? "index," : "")
          << "buffer,buffer,buffer,view<[%DB]xi8>,buffer)\n";
    } else if (input.selected) {
      source
          << "  template.apply<@llm.ffn." << selected
          << ">(%C,%D,%F,%X,%T,%GT,%UT,%DT,%GB,%UB,%DB,%count,%x,%ids,%weights,%gv,%uv,%dv,%out"
          << (input.seeded ? ",%seed" : "")
          << ") : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,view<"
          << gate_shape << ">,view<[%UB]xi8>,view<[%DB]xi8>,buffer"
          << (input.seeded ? ",buffer" : "") << ")\n";
    } else {
      source
          << "  template.apply<@llm.ffn.direct_routed"
          << (input.residual ? "_residual" : "")
          << ">(%C,%D,%F,%X,%T,%GT,%UT,%DT,%GB,%UB,%DB,%count,%x,%rv,%gv,%uv,%dv,%out) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<"
          << router_shape << ">,view<" << gate_shape
          << ">,view<[%UB]xi8>,view<[%DB]xi8>,buffer)\n";
    }
    source << "  command.return\n}\n";
    std::string error;
    loomc_module_t *raw_module = nullptr;
    const std::vector<std::string> products = {
        Runfile(std::string("lib/programs/ffn/direct_routed") +
                (bytecode ? ".loombc" : "_text.loom")),
        Runfile("lib/platforms/amdgpu/gfx11/targets.loom")};
    ASSERT_TRUE(linker->Prepare(products, &setup_error)) << setup_error;
    bool internal_error = false;
    const bool succeeded = linker->Link(source.str(), products, {"probe.root"},
                                        &raw_module, &error, &internal_error);
    ASSERT_FALSE(internal_error) << error;
    Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                       loomc_module_release);
    if (!bytecode && succeeded) {
      auto products_bc = products;
      products_bc.front() = Runfile("lib/programs/ffn/direct_routed.loombc");
      hrx::loomify_gguf::testing::ExpectPreparedParity(
          *linker, source.str(), products_bc, {"probe.root"}, module.get());
    }
    EXPECT_EQ(succeeded, input.expected) << error;
    if (succeeded && input.expected_grouped >= 0) {
      loomc_source_t *raw_text = nullptr;
      status = loomc_module_serialize_text_to_source(
          raw_module, nullptr, loomc_allocator_system(), &raw_text);
      ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
      Owner<loomc_source_t, loomc_source_release> text(raw_text,
                                                       loomc_source_release);
      const auto bytes = loomc_source_contents(raw_text);
      const std::string ir(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
      EXPECT_EQ(ir.find("kernel.launch @llm.experts.group64_counts_large[") !=
                    std::string::npos,
                input.expected_grouped != 0);
    }
    if (!bytecode)
      return;
    if (!input.expected) {
      EXPECT_EQ(raw_module, nullptr);
      EXPECT_FALSE(error.empty());
    }
  }
  ASSERT_TRUE(bytecode) << "missing grouped-route format witness";
}
INSTANTIATE_TEST_SUITE_P(
    SourceAndBytecode, RoutedMaterializationTest, ::testing::ValuesIn([] {
      std::vector<RoutedMaterializationTest::ParamType> groups{{false, 0}};
      for (int group = 0; group < kGroupCount; ++group)
        groups.emplace_back(true, group);
      return groups;
    }()),
    [](const ::testing::TestParamInfo<RoutedMaterializationTest::ParamType>
           &info) {
      return std::string(std::get<0>(info.param) ? "BytecodeGroup0"
                                                 : "SourceGroup0") +
             std::to_string(std::get<1>(info.param));
    });
} // namespace
