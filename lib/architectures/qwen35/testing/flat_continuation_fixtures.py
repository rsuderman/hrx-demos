#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete flat-bank FFN continuation: extent, gaps and dependent calls.

The four-value scalar oracle uses independently encoded K-block coefficients.
Every incoming C row is defined; sparse state descriptors do not compact rows.
"""

import importlib.util
import math
from pathlib import Path
import sys

helper, destination = sys.argv[1:]
spec = importlib.util.spec_from_file_location("fixture_helpers", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
h.out.clear()
E, F, C, BANK = 1024, 3584, 17, 8388608
GB, DB = E * F // 256 * 144, E * F // 256 * 176
WORDS, GROUPS = BANK // 4, BANK // 1024
h.emit(
    "command.decl @loomify.qwen.ffn_continuation(%rows:index,%schedule:index,%layer:index,%verification:index,%spans:index) launch(%parameters:buffer,%residual:buffer,%count:buffer)\n"
)


def advance(values):
    mean = sum(x * x for x in values) / 4
    normalized = [
        h.f16(h.f32(h.f32(x / math.sqrt(mean + 1e-6)) * 3.96875)) for x in values
    ]
    total = sum(normalized) * (E // 4)
    gate = [h.f32(total * h.f16((k + 1) / 4096)) for k in range(4)]
    up = [h.f32(total * h.f16((4 - k) / 8192)) for k in range(4)]
    activated = [h.f32(h.f32(g / (1 + math.exp(-g))) * u) for g, u in zip(gate, up)]
    packed = [h.f16(x) for x in activated]
    return [
        h.f32(values[k] + h.f32(sum(packed) * (F // 4) * h.f16((k + 1) / 4096)))
        for k in range(4)
    ]


# Same integer-only parameter-bank preservation technique as live_qwen fixtures:
# command.parameter chooses opaque offsets; never predict those offsets here.
for action in ("snapshot", "unchanged"):
    args = "%root:buffer,%before:buffer" + (
        ",%flags:buffer" if action == "unchanged" else ""
    )
    h.emit(f"""kernel.def @flat.{action}() {{
  %groups = index.constant {GROUPS} : index
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch({args}) {{
  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %threads = index.constant 256 : index
  %base = index.mul %group,%threads : index
  %i = index.add %base,%lane : index
  %origin = index.constant 0 : offset
  %root_v = buffer.view %root[%origin] : buffer -> view<{WORDS}xi32>
  %before_v = buffer.view %before[%origin] : buffer -> view<{WORDS}xi32>
  %actual = view.load %root_v[%i] : view<{WORDS}xi32> -> i32
""")
    if action == "snapshot":
        h.emit(f"  view.store %actual,%before_v[%i] : i32,view<{WORDS}xi32>\n")
    else:
        h.emit(f"""  %expected = view.load %before_v[%i] : view<{WORDS}xi32> -> i32
  %different = scalar.cmpi ne,%actual,%expected : i32
  %flag = scalar.extui %different : i1 to i32
  %sum = kernel.workgroup.reduce<addi> %flag : i32
  %zero = index.constant 0 : index
  %first = index.cmp eq,%lane,%zero : index
  scf.if %first {{
    %flags_v = buffer.view %flags[%origin] : buffer -> view<{GROUPS}xi32>
    view.store %sum,%flags_v[%group] : i32,view<{GROUPS}xi32>
  }}
""")
    h.emit("  kernel.return\n}\n")

for label, spans, gap, steps in [
    ("single", 1, 0, 1),
    ("two", 2, 0, 1),
    ("gap", 2, 1, 1),
    ("dependent_gap", 2, 1, 2),
    ("full", 2, 0, 1),
    ("empty", 2, 0, 1),
]:
    name = "flat." + label
    initial = [[float((-1 if r % 2 else 1) * (r + 1))] * 4 for r in range(C)]
    expected = initial
    for step in range(steps):
        extent = (
            0
            if label == "empty"
            else (17 if label == "full" else (8 if gap and step == 0 else 5))
        )
        expected = [advance(v) if r < extent else v for r, v in enumerate(expected)]
    init = (
        h.prefix()
        + h.weight_body(12, E, "gate", "gate", "g")
        + h.weight_body(12, E, "up", "up", "u")
    )
    init += f"  %H = index.constant {E} : index\n  %hidden = index.cmp ult,%channel,%H : index\n  scf.if %hidden {{\n"
    init += h.weight_body(13, F, "down", "down", "d")
    init += f"  %gamma_view = buffer.view %gamma[%origin] : buffer -> view<{E}xf32>\n  %gamma_value = scalar.constant 3.96875 : f32\n  view.store %gamma_value,%gamma_view[%channel] : f32,view<{E}xf32>\n"
    init += h.store_pattern(C, E, "residual", initial, "initial") + "  }\n"
    h.kernel(
        name + ".init",
        F,
        "%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer",
        init,
    )
    h.kernel(
        "test.expected." + name,
        E,
        "%residual:buffer",
        h.prefix() + h.store_pattern(C, E, "residual", expected, "expected"),
    )
    h.emit(f"""func.def @{name}.metadata(%epoch0:buffer,%epoch1:buffer) {{
  %origin = index.constant 0 : offset
""")
    for step in range(2):
        extent = (
            0
            if label == "empty"
            else (17 if label == "full" else (8 if gap and step == 0 else 5))
        )
        descriptors = (
            [5, 60, 0, 3, -1]
            if spans == 1
            else (
                [2, 60 + step * 2, 1 if gap and step == 0 else 0, 3, -1]
                + [3, step * 3, 5 if gap and step == 0 else 2, 7, -1]
            )
        )
        if label == "full":
            descriptors = [8, 0, 0, 3, -1, 9, 0, 8, 7, -1]
        if label == "empty":
            descriptors = []
        active_spans = 0 if label == "empty" else spans
        for i, value in enumerate([extent, active_spans, 0, *descriptors]):
            h.emit(f"  %v{step}_{i} = scalar.constant {value} : i32\n")
        h.emit(
            f"  %e{step} = buffer.view %epoch{step}[%origin] : buffer -> view<1048xi32>\n"
        )
        for i in range(3 + len(descriptors)):
            h.emit(f"  view.store %v{step}_{i},%e{step}[{i}] : i32,view<1048xi32>\n")
    h.emit("  func.return\n}\n")
    h.emit(
        f"""func.def @{name}.expected(%root:buffer,%residual:buffer,%epoch0:buffer,%epoch1:buffer,%flags:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {E} : index
  %origin = index.constant 0 : offset
  %out = buffer.view %flags[%origin] : buffer -> view<{GROUPS}xi32>
  %groups = index.constant {GROUPS} : index
  %z32 = scalar.constant 0 : i32
  scf.for %channel = [%zero to %end step %one] {{
    func.call @test.expected.{name}.body(%channel,%residual) : (index,buffer) -> ()
  }}
  scf.for %i = [%zero to %groups step %one] {{ view.store %z32,%out[%i] : i32,view<{GROUPS}xi32> }}
  func.return
}}
command.def @{name}.actual() launch(%root:buffer,%residual:buffer,%epoch0:buffer,%epoch1:buffer,%flags:buffer) {{
  %layer = index.constant 0 : index
  %rows = index.constant {C} : index
  %spans = index.constant {spans} : index
  %zero = index.constant 0 : index
  %gb = index.constant {GB} : index
  %db = index.constant {DB} : index
  %hidden = index.constant {E} : index
  %gate = command.parameter %root,"blk.{{}}.ffn_gate.weight"[%layer] : view<[%gb]xi8>
  %up = command.parameter %root,"blk.{{}}.ffn_up.weight"[%layer] : view<[%gb]xi8>
  %down = command.parameter %root,"blk.{{}}.ffn_down.weight"[%layer] : view<[%db]xi8>
  %gamma = command.parameter %root,"blk.{{}}.post_attention_norm.weight"[%layer] : view<[%hidden]xf32>
  kernel.launch @{name}.init(%gate,%up,%down,%gamma,%residual) : (view<[%gb]xi8>,view<[%gb]xi8>,view<[%db]xi8>,view<[%hidden]xf32>,buffer)
  %bytes = index.constant {BANK} : offset
  %before = buffer.alloca<global> align(256) %bytes : buffer
  kernel.launch @flat.snapshot(%root,%before) : (buffer,buffer)
  command.launch @loomify.qwen.ffn_continuation[%rows,%rows,%layer,%zero,%spans](%root,%residual,%epoch0) : [index,index,index,index,index](buffer,buffer,buffer)
"""
    )
    if steps == 2:
        h.emit(
            "  command.launch @loomify.qwen.ffn_continuation[%rows,%rows,%layer,%zero,%spans](%root,%residual,%epoch1) : [index,index,index,index,index](buffer,buffer,buffer)\n"
        )
    h.emit(
        f"""  kernel.launch @flat.unchanged(%root,%before,%flags) : (buffer,buffer,buffer)
  command.return
}}
check.scenario @{name}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %root_owner = check.generate.fill value(77) : tensor<{BANK+512}xi8>
    %root = check.tensor.view %root_owner offset(256) : tensor<{BANK+512}xi8> -> tensor<{BANK}xi8>
    %root_prefix = check.tensor.view %root_owner offset(0) : tensor<{BANK+512}xi8> -> tensor<256xi8>
    %root_suffix = check.tensor.view %root_owner offset({BANK+256}) : tensor<{BANK+512}xi8> -> tensor<256xi8>
    %residual_owner = check.generate.fill value(-99.0) : tensor<{C*E+128}xf32>
    %residual = check.tensor.view %residual_owner offset(256) : tensor<{C*E+128}xf32> -> tensor<{C*E}xf32>
    %prefix = check.tensor.view %residual_owner offset(0) : tensor<{C*E+128}xf32> -> tensor<64xf32>
    %suffix = check.tensor.view %residual_owner offset({(C*E+64)*4}) : tensor<{C*E+128}xf32> -> tensor<64xf32>
    %epoch0 = check.generate.fill value(0) : tensor<1048xi32>
    %epoch1 = check.generate.fill value(0) : tensor<1048xi32>
    %flags = check.generate.fill value(99) : tensor<{GROUPS}xi32>
    check.generate<@{name}.metadata>(%epoch0,%epoch1) : (tensor<1048xi32>,tensor<1048xi32>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%root,%residual,%epoch0,%epoch1,%flags) : (tensor<{BANK}xi8>,tensor<{C*E}xf32>,tensor<1048xi32>,tensor<1048xi32>,tensor<{GROUPS}xi32>) -> () {{
      check.expect.approximate actual(%residual_owner) expected(%residual_owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{C*E+128}xf32>,tensor<{C*E+128}xf32>
"""
    )
    for item, typ in [
        ("root_prefix", "256xi8"),
        ("root_suffix", "256xi8"),
        ("prefix", "64xf32"),
        ("suffix", "64xf32"),
        ("epoch0", "1048xi32"),
        ("epoch1", "1048xi32"),
        ("flags", f"{GROUPS}xi32"),
    ]:
        h.emit(
            f"      check.expect.bitwise actual(%{item}) expected(%{item}) : tensor<{typ}>\n"
        )
    h.emit("    }\n  }\n  check.return\n}\n")
Path(destination).write_text("".join(h.out))
