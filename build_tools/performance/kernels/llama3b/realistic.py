#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Write two checked full-cut scenarios using external real inputs and golden NPY."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from npy_inputs import checked_file


def module(directory):
    args = "%count: buffer, %lhs: buffer, %rhs: buffer, %gamma: buffer, %gate: buffer, %up: buffer, %output: buffer, %golden: buffer"
    text = f"""// External golden values are an independent oracle, not measured work.
command.decl @compatible_gated.complete_cut() launch(%count: buffer, %lhs: buffer, %rhs: buffer, %gamma: buffer, %gate: buffer, %up: buffer, %output: buffer)
command.def @llama3b.realistic() launch({args}) {{
  command.launch @compatible_gated.complete_cut(%count, %lhs, %rhs, %gamma, %gate, %up, %output) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}}
func.def @llama3b.golden({args}) {{
  %origin = index.constant 0 : offset
  %count_origin = index.constant 8 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %width = index.constant 8192 : index
  %counts = buffer.view %count[%count_origin] : buffer -> view<1xi32>
  %n32 = view.load %counts[0] : view<1xi32> -> i32
  %n0 = index.cast %n32 : i32 to index
  %n = index.assume %n0 [range(%n0, 0, 128)] : index
  %end = index.mul %n, %width : index
  %src = buffer.view %golden[%origin] : buffer -> view<1048576xf32>
  %dst = buffer.view %output[%origin] : buffer -> view<1048576xf32>
  scf.for %i = [%zero to %end step %one] {{
    %value = view.load %src[%i] : view<1048576xf32> -> f32
    view.store %value, %dst[%i] : f32, view<1048576xf32>
  }}
  func.return
}}
"""
    fields = {
        "lhs": ("<f4", 393216),
        "rhs": ("<f4", 393216),
        "gamma": ("<f4", 3072),
        "gate": ("|i1", 14155776),
        "up": ("|i1", 14155776),
        "golden": ("<f4", 1048576),
    }
    for active in (19, 128):
        root = Path(directory) / f"active{active}"
        text += f"check.scenario @llama3b.realistic.active{active} {{\n  check.trial[1](%trial: index, %entropy: check.entropy) {{\n"
        text += f"    %count = check.generate.fill value({active}) : tensor<3xi32>\n"
        for name, (dtype, count) in fields.items():
            typ = {"<f4": "f32", "|i1": "i8"}[dtype]
            path = checked_file(
                root, name, dtype, count, active * 8192 if name == "golden" else 0
            )
            text += f"    %{name} = check.file.read.npy path({path}) : tensor<{count}x{typ}>\n"
        text += """    %owner = check.generate.fill value(123.5) : tensor<1048580xf32>
    %output = check.tensor.view %owner offset(8) : tensor<1048580xf32> -> tensor<1048576xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<1048580xf32> -> tensor<2xf32>
    %suffix = check.tensor.view %owner offset(4194312) : tensor<1048580xf32> -> tensor<2xf32>
"""
        inactive = (128 - active) * 8192
        if inactive:
            text += f"    %inactive = check.tensor.view %output offset({active*8192*4}) : tensor<1048576xf32> -> tensor<{inactive}xf32>\n"
        types = "tensor<3xi32>, tensor<393216xf32>, tensor<393216xf32>, tensor<3072xf32>, tensor<14155776xi8>, tensor<14155776xi8>, tensor<1048576xf32>, tensor<1048576xf32>"
        text += f"    check.compare<@llama3b.realistic, @llama3b.golden>(%count, %lhs, %rhs, %gamma, %gate, %up, %output, %golden) : ({types}) -> () {{\n"
        text += "      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<1048580xf32>, tensor<1048580xf32>\n"
        for name, typ, count in [
            ("count", "i32", 3),
            *[(n, {"<f4": "f32", "|i1": "i8"}[d], c) for n, (d, c) in fields.items()],
            ("prefix", "f32", 2),
            ("suffix", "f32", 2),
        ]:
            text += f"      check.expect.bitwise actual(%{name}) expected(%{name}) : tensor<{count}x{typ}>\n"
        if inactive:
            text += f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{inactive}xf32>\n"
        text += "    }\n  }\n  check.return\n}\n"
        text += f"check.benchmark<@llama3b.realistic.active{active}> @llama3b.realistic.active{active}.benchmark\n"
    return text


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: realistic.py EXTERNAL_DATA_DIRECTORY OUTPUT.loom")
    Path(sys.argv[2]).write_text(module(sys.argv[1]))
