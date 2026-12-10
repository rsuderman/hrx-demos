#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Frozen independent adjacent/temperature anchors over the shared YaRN oracle."""

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


helper, yarn_helper, output, capacity = sys.argv[1:5]
profile = sys.argv[5] if len(sys.argv) == 6 else "baseline"
h = load("routed_fixture_helpers", helper)
y = load("yarn_oracle", yarn_helper)
c = int(capacity)
assert c in (1, 17, 512)
profiles = {
    "baseline": (next(p for p in y.PROFILES if p.name == "ministral"), 0.1),
    "general": (
        y.Profile(
            "general", 128, 128, 500000, 8, 8193, 262144, fast=16, slow=2, complete=1.25
        ),
        0.25,
    ),
    "zero": (
        y.Profile(
            "zero", 128, 128, 10000, 0.5, 31, 262144, fast=8, slow=2, complete=1.125
        ),
        0.0,
    ),
    "large": (
        y.Profile("large", 128, 128, 1e30, 2, 1 << 32, 262144, complete=1.125),
        0.5,
    ),
}
p, scale = profiles[profile]
facts = y.facts(p)
out = h.Emit()
out.add(
    "kernel.decl @mistral3.prepare_qk(%rows:index,%heads:index,%query:index) launch(%query_flag:index,%capacity:index,%step:f32,%factor:f32,%low:f32,%high:f32,%amplitude:f32,%scale:f32,%original:index,%origin:offset,%epoch:buffer,%input:buffer,%output:buffer)"
)
heads, width = 2, 256
# Closed finite inputs, nonzero alternating signs and distinct adjacent partners.
head_values = [
    [h.F((1 + (i % 11)) / 16 * (-1 if i % 3 else 1) * (head + 1)) for i in range(128)]
    for head in range(heads)
]
base_values = [x for head in head_values for x in head]
input_values = base_values * c
raw = struct.pack("<" + "f" * len(input_values), *input_values)
# Same existing rodata loader motif; no per-element expected calculation on GPU.
out.add(f'global.rodata.def @mistral.input = bytes("{raw.hex()}")')
out.func("mistral.load_input", ["destination"])
out.add(f"""  %source = global.load @mistral.input : buffer
  %src = buffer.view %source[%origin] : buffer -> view<{len(raw)}xi8>
  %dst = buffer.view %destination[%origin] : buffer -> view<{len(raw)}xi8>
  %zero = index.constant 0 : index
  %limit = index.constant {len(raw)} : index
  %step = index.constant 16 : index
  scf.for %i = [%zero to %limit step %step] {{
    %v = vector.load %src[%i] : view<{len(raw)}xi8> -> vector<16xi8>
    vector.store %v,%dst[%i] : vector<16xi8>,view<{len(raw)}xi8>
  }}""")
out.end()
if p.original < p.context:
    positions = (
        (0, p.original - 1, p.original, 2 * p.original - 1, 2 * p.original, 262143)
        if c == 1
        else (p.original - 1, 2 * p.original - 1)
    )
    if profile != "baseline":
        positions += (p.original + 1,)
else:
    positions = (0, p.context - 1)
cases = [(position, 1) for position in positions]
cases += [
    (min(p.original, p.context // 2), n) for n in sorted(set((-1, 0, c // 2, c, c + 1)))
]
cases += [(-1, 1), (262144, 1)]
records = []
cases = list(dict.fromkeys(cases))
for position, count in cases:
    valid = (
        min(count, c, 262144 - position)
        if 0 < count <= c and 0 <= position < 262144
        else 0
    )
    qvalues, kvalues = [], []
    max_bound = 0.0
    for row in range(c):
        if row >= valid:
            qvalues += [0.0] * width
            kvalues += [0.0] * width
            continue
        absolute = position + row
        temperature = h.F(1 + float(h.F(scale)) * math.log(absolute // p.original + 1))
        for values in head_values:
            # Reuse only the independent host equations, with an explicitly
            # adjacent layout. Production never participates in this reference.
            permuted = values[::2] + values[1::2]
            rotated, _, _ = y.rotate(permuted, absolute, p, facts)
            for lane in range(128):
                mapped = lane // 2 + (lane % 2) * 64
                own = rotated[mapped]
                kvalues.append(own)
                qvalues.append(h.F(own * temperature))
                rotary_bound = (
                    2e-5
                    + 2e-5
                    * (abs(values[lane]) + abs(values[lane ^ 1]))
                    * facts["amplitude"]
                )
                query_bound = (
                    abs(temperature) * rotary_bound
                    + 3e-7 * abs(own)
                    + 2**-23 * max(1, abs(own * temperature))
                )
                max_bound = max(max_bound, rotary_bound, query_bound)
    name = f"{p.name}_c{c}_a{count if count >= 0 else 'negative'}_p{position if position >= 0 else 'negative'}"
    args = ["input", "epoch", "query", "key"]
    out.func(name + ".init", args)
    out.add("  func.call @mistral.load_input(%input) : (buffer)")
    out.view("epoch", 24, "i32")
    out.put("epoch", 16, count, 24, "i32")
    out.put("epoch", 17, position, 24, "i32")
    out.end()
    declarations = (
        "  %C = index.constant "
        + str(c)
        + f" : index\n  %heads = index.constant 2 : index\n  %capacity = index.constant 262144 : index\n  %origin = index.constant 64 : offset\n  %original = index.constant {p.original} : index\n  %yes = index.constant 1 : index\n  %no = index.constant 0 : index\n  %scale = scalar.constant {float(h.F(scale))!r} : f32\n"
    )
    for key, value in facts.items():
        declarations += f"  %{key} = scalar.constant {float(value)!r} : f32\n"
    declarations += "  kernel.launch @mistral3.prepare_qk[%C,%heads,%yes](%yes,%capacity,%step,%factor,%low,%high,%amplitude,%scale,%original,%origin,%epoch,%input,%query) : [index,index,index](index,index,f32,f32,f32,f32,f32,f32,index,offset,buffer,buffer,buffer)\n"
    declarations += "  kernel.launch @mistral3.prepare_qk[%C,%heads,%no](%no,%capacity,%step,%factor,%low,%high,%amplitude,%scale,%original,%origin,%epoch,%input,%key) : [index,index,index](index,index,f32,f32,f32,f32,f32,f32,index,offset,buffer,buffer,buffer)"
    out.command(name + ".actual", args, declarations)
    for key, values in (("query", qvalues), ("key", kvalues)):
        data = struct.pack("<" + "f" * len(values), *values)
        symbol = name + ".expected_" + key
        out.add(f'global.rodata.def @{symbol} = bytes("{data.hex()}")')
    out.func(name + ".expected", args)
    for key in ("query", "key"):
        out.add(f"""  %{key}_source = global.load @{name}.expected_{key} : buffer
  %{key}_src = buffer.view %{key}_source[%origin] : buffer -> view<{c * width}xf32>
  %{key}_dst = buffer.view %{key}[%origin] : buffer -> view<{c * width}xf32>
  %{key}_zero = index.constant 0 : index
  %{key}_limit = index.constant {c * width} : index
  %{key}_step = index.constant 1 : index
  scf.for %{key}_i = [%{key}_zero to %{key}_limit step %{key}_step] {{
    %{key}_value = view.load %{key}_src[%{key}_i] : view<{c * width}xf32> -> f32
    view.store %{key}_value,%{key}_dst[%{key}_i] : f32,view<{c * width}xf32>
  }}""")
    out.end()
    tensors = [
        ("input", c * width, "f32", -99.0),
        ("epoch", 24, "i32", 123),
        ("query", c * width, "f32", 99.0),
        ("key", c * width, "f32", 99.0),
    ]
    generated = h.Emit()
    generated.lines = []
    generated.scenario(
        name,
        tensors,
        ["query", "key", "input", "epoch"],
        approx=(
            {}
            if not valid or position == 0
            else {"query": (max_bound, 0), "key": (max_bound, 0)}
        ),
    )
    for line in generated.lines:
        if line.startswith("    check.compare<") and valid < c:
            for key in ("query", "key"):
                out.add(
                    f"    %{key}_invalid = check.tensor.view %{key} offset({valid * width * 4}) : tensor<{c * width}xf32> -> tensor<{(c-valid) * width}xf32>"
                )
        out.lines.append(line)
        if "check.expect.approximate actual(%key)" in line and valid < c:
            for key in ("query", "key"):
                out.add(
                    f"      check.expect.bitwise actual(%{key}_invalid) expected(%{key}_invalid) : tensor<{(c-valid) * width}xf32>"
                )
    records.append(
        dict(
            profile=profile,
            original=p.original,
            temperature_scale=scale,
            resolved=facts,
            capacity=c,
            count=count,
            position=position,
            valid_rows=valid,
            fixed_propagated_bound=max_bound,
        )
    )
if c == 1 and profile == "baseline":
    out.add("kernel.decl @mistral3.fixture.temperature() launch(%output:buffer)")
    out.command(
        "temperature.actual",
        ["output"],
        "  kernel.launch @mistral3.fixture.temperature(%output) : (buffer)",
    )
    out.func("temperature.expected", ["output"])
    out.view("output", 16)
    for bucket in range(16):
        out.put("output", bucket, h.F(1 + float(h.F(0.1)) * math.log(bucket + 1)), 16)
    out.end()
    out.scenario(
        "temperature",
        [("output", 16, "f32", 99.0)],
        ["output"],
        init=False,
        approx={"output": (3e-7, 0)},
    )
Path(output).write_text("".join(out.lines))
Path(output).with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n")
