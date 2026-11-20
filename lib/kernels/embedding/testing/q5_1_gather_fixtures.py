#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Q5_1 first/middle/final-row gathers from independent physical/value anchors."""

import importlib.util
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[2]).parent))
from q5_1_fixtures import weights
from iq3_s_fixtures import helpers

h = helpers(sys.argv[1])
text = [
    "// Copyright 2026 AMD ROCm Software\n// SPDX-License-Identifier: MIT\n",
    "template.decl @llm.embedding.gather_f32(%R:index,%H:index,%V:index,%tag:index,%B:index,%ids:buffer,%weight:view<[%B]xi8>,%out:view<[%R]x[%H]xf32>)\n",
]
for hidden, vocabulary in ((32, 3), (640, 262144), (32768, 3)):
    name = f"q51_gather_h{hidden}_v{vocabulary}"
    row_bytes = (hidden // 32) * 24
    total = row_bytes * vocabulary
    ids = (0, vocabulary // 2, vocabulary - 1)
    wire, logical = weights(h, hidden, 3)
    for ordinal, token in enumerate(ids):
        bank = f"{name}.weight{ordinal}"
        text.append(h.bank(bank, wire[ordinal * row_bytes : (ordinal + 1) * row_bytes]))
        copy = h.copy_body(bank, "weight", row_bytes, "i8")
        copy = copy.replace(
            "  %dst_weight = buffer.view %weight[%origin_weight]",
            f"  %destination = index.constant {token*row_bytes} : offset\n  %dst_weight = buffer.view %weight[%destination]",
        )
        text.append(
            f"func.def @{name}.row{ordinal}(%weight:buffer) {{\n"
            + copy
            + "  func.return\n}\n"
        )
    text.append(
        h.bank(
            name + ".expected_data",
            b"".join(struct.pack("<f", v) for row in logical for v in row),
        )
    )
    text.append(f"func.def @{name}.init(%weight:buffer,%ids:buffer) {{\n")
    for ordinal in range(3):
        text.append(f"  func.call @{name}.row{ordinal}(%weight) : (buffer) -> ()\n")
    text.append(
        "  %zero = index.constant 0 : offset\n  %v = buffer.view %ids[%zero] : buffer -> view<3xi32>\n"
    )
    for n, token in enumerate(ids):
        text.append(
            f"  %id{n} = scalar.constant {token} : i32\n  view.store %id{n},%v[{n}] : i32,view<3xi32>\n"
        )
    text.append("  func.return\n}\n")
    text.append(
        f"func.def @{name}.expected(%weight:buffer,%ids:buffer,%out:buffer) {{\n"
        + h.copy_body(name + ".expected_data", "out", 3 * hidden, "f32")
        + "  func.return\n}\n"
    )
    text.append(
        f"""command.def @{name}.actual() launch(%weight:buffer,%ids:buffer,%out:buffer) {{
  %R = index.constant 3 : index
  %H = index.constant {hidden} : index
  %V = index.constant {vocabulary} : index
  %tag = index.constant 7 : index
  %B = index.constant {total} : index
  %zero = index.constant 0 : offset
  %w = buffer.view %weight[%zero] : buffer -> view<[%B]xi8>
  %o = buffer.view %out[%zero] : buffer -> view<[%R]x[%H]xf32>
  template.apply<@llm.embedding.gather_f32>(%R,%H,%V,%tag,%B,%ids,%w,%o) : (index,index,index,index,index,buffer,view<[%B]xi8>,view<[%R]x[%H]xf32>)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %weight_owner = check.generate.fill value(0) : tensor<{total+512}xi8>
    %weight = check.tensor.view %weight_owner offset(256) : tensor<{total+512}xi8> -> tensor<{total}xi8>
    %ids = check.generate.fill value(0) : tensor<3xi32>
    check.generate<@{name}.init>(%weight,%ids) : (tensor<{total}xi8>,tensor<3xi32>) -> ()
    %owner = check.generate.fill value(-99.0) : tensor<{3*hidden+8}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{3*hidden+8}xf32> -> tensor<{3*hidden}xf32>
    check.compare<@{name}.actual,@{name}.expected>(%weight,%ids,%out) : (tensor<{total}xi8>,tensor<3xi32>,tensor<{3*hidden}xf32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<{3*hidden+8}xf32>
      check.expect.bitwise actual(%weight_owner) expected(%weight_owner) : tensor<{total+512}xi8>
      check.expect.bitwise actual(%ids) expected(%ids) : tensor<3xi32>
    }}
  }}
  check.return
}}
"""
    )
Path(sys.argv[3]).write_text("".join(text))
