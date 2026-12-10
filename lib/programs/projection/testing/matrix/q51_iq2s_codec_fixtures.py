#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Physical codec bit witnesses using independent literal/encoded test values."""

from pathlib import Path
import struct
import sys
from iq3_s_fixtures import helpers
from q5_1_fixtures import weights as q51_weights
from iq2_s_fixtures import weights as iq2_weights


def emit(h, output):
    text = ["// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"]
    text.append(h.fixture_config(tokens=512))
    text.append(
        "template.decl @ggml.block32.word(%tag:index,%w:buffer,%row:offset,%block:index,%word:index) -> (vector<4xi8>,f32,f32)\n"
    )
    text.append(
        "func.decl @ggml_iq2_s_values(%w:buffer,%origin:offset,%group:index) -> (vector<32xf32>)\n"
    )
    for tag, width, columns in (
        (7, 32, 3),
        (7, 640, 7),
        (7, 32768, 1),
        (22, 256, 13),
        (22, 2048, 7),
        (22, 5120, 1),
    ):
        name = f"physical_q{tag}_k{width}_n{columns}"
        wire, logical = (q51_weights if tag == 7 else iq2_weights)(h, width, columns)
        values = [v for row in logical for v in row]
        unit = 4 if tag == 7 else 32
        packets = width * columns // unit
        per_row = width // unit
        row_bytes = (width // 32) * 24 if tag == 7 else (width // 256) * 82
        wb, elements = len(wire), len(values)
        text += [
            h.bank(name + ".weights", wire),
            h.bank(name + ".values", b"".join(struct.pack("<f", x) for x in values)),
        ]
        text.append(
            f"func.def @{name}.init(%weight:buffer) {{\n"
            + h.copy_body(name + ".weights", "weight", wb, "i8")
            + "  func.return\n}\n"
        )
        text.append(
            f"func.def @{name}.expected(%weight:buffer,%out:buffer) {{\n"
            + h.copy_body(name + ".values", "out", elements, "f32")
            + "  func.return\n}\n"
        )
        body = f"""  %packet_count = index.constant {packets} : index
  %per_row = index.constant {per_row} : index
  %row_bytes = index.constant {row_bytes} : offset
  %unit = index.constant {unit} : index
  %eight = index.constant 8 : index
  %zero = index.constant 0 : offset
  %step = index.constant 256 : index
  %thread = kernel.workitem.id<x> : index
  %out = buffer.view %output[%zero] : buffer -> view<{elements}xf32>
  scf.for %packet = [%thread to %packet_count step %step] {{
    %row = index.div %packet, %per_row : index
    %within_row = index.rem %packet, %per_row : index
    %block = index.div %within_row, %eight : index
    %within = index.rem %within_row, %eight : index
    %row_origin = index.scale %row, %row_bytes : index,offset -> offset
"""
        if tag == 7:
            body += """    %tag = index.constant 7 : index
    %codes, %d, %m = template.apply<@ggml.block32.word>(%tag,%weight,%row_origin,%block,%within) : (index,buffer,offset,index,index) -> (vector<4xi8>,f32,f32)
    %f = vector.sitofp %codes : vector<4xi8> to vector<4xf32>
    %dv = vector.splat %d : vector<4xf32>
    %mv = vector.splat %m : vector<4xf32>
    %scaled = vector.mulf %f,%dv : vector<4xf32>
    %decoded = vector.addf %scaled,%mv : vector<4xf32>
"""
        else:
            body += """    %block_bytes = index.constant 82 : offset
    %block_origin = index.scale %block,%block_bytes : index,offset -> offset
    %origin = index.add %row_origin,%block_origin : offset
    %decoded = func.call @ggml_iq2_s_values(%weight,%origin,%within) : (buffer,offset,index) -> (vector<32xf32>)
"""
        body += f"""    %column = index.mul %packet,%unit : index
    vector.store %decoded,%out[%column] : vector<{unit}xf32>,view<{elements}xf32>
  }}
  kernel.return
"""
        text.append(f"""kernel.def @{name}.kernel(%groups:index) {{
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch(%weight:buffer,%output:buffer) {{
{body}}}
command.def @{name}.actual() launch(%weight:buffer,%output:buffer) {{
  %one = index.constant 1 : index
  kernel.launch @{name}.kernel[%one](%weight,%output) : [index](buffer,buffer)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %weight_owner = check.generate.fill value(-37) : tensor<{wb+512}xi8>
    %weight = check.tensor.view %weight_owner offset(256) : tensor<{wb+512}xi8> -> tensor<{wb}xi8>
    check.generate<@{name}.init>(%weight) : (tensor<{wb}xi8>) -> ()
    %owner = check.generate.fill value(-99.0) : tensor<{elements+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{elements+8}xf32> -> tensor<{elements}xf32>
    check.compare<@{name}.actual,@{name}.expected>(%weight,%output) : (tensor<{wb}xi8>,tensor<{elements}xf32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<{elements+8}xf32>
      check.expect.bitwise actual(%weight_owner) expected(%weight_owner) : tensor<{wb+512}xi8>
    }}
  }}
  check.return
}}
""")
    Path(output).write_text("".join(text))


if __name__ == "__main__":
    emit(helpers(sys.argv[1]), sys.argv[2])
