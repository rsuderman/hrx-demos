#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Selected exact shared weights, stored gamma and original-F32 scalar gate.

Uses the maintained independent scalar quantization/codec oracle. The sparse
selected down rows keep the witness bounded without changing original strides.
Expected values and propagated finite merge bounds are frozen before GPU work.
Usage: real_shared_fixtures.py ROUTED_HELPERS REAL_HELPERS FACTS_JSON OUTPUT_DIR [CAPACITY ACTIVE]
The native facts may select witness_layer; independent role tags and encoded strides come from that layer.
"""

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


h = load("routed_oracles", sys.argv[1])
r = load("actual_oracles", sys.argv[2])
facts = json.loads(Path(sys.argv[3]).read_text())
records = facts["tensors"]
if isinstance(records, list):
    records = {record["name"]: record for record in records}
layer = facts.get("witness_layer", 0)
prefix = f"blk.{layer}."
D, F = records[prefix + "ffn_gate_exps.weight"]["dims"][:2]
assert (D, F) in ((2048, 512), (3072, 1024))
if D == 3072:
    facts = dict(facts, expert_geometry=[D, F, 256, 8])
a = r.Actual(h, facts, records[prefix + "ffn_down_exps.weight"]["tag"])
capacity = int(sys.argv[5]) if len(sys.argv) > 5 else 1
active = int(sys.argv[6]) if len(sys.argv) > 6 else 1
assert capacity in (1, 17, 512)
valid = active if 0 <= active <= capacity else 0
destination = Path(sys.argv[4])
destination.mkdir(parents=True, exist_ok=True)
roles = {}
for name, dims in (("gate", [D, F]), ("up", [D, F]), ("down", [F, D])):
    key = prefix + "ffn_" + name + "_shexp.weight"
    tag = a.records[key]["tag"]
    assert tag in (12, 14, 8)
    roles[name] = a.record(key, tag, dims, "shared_" + name)
scalar = a.record(prefix + "ffn_gate_inp_shexp.weight", 0, [D], "shared_router")
norm_record = a.norm or a.record(prefix + "post_attention_norm.weight", 0, [D], "norm")
gamma, gamma_bytes = a.floats(norm_record)
scalar_weights, scalar_bytes = a.floats(scalar)
residual = [h.F(0.125 * v) for v in h.xrow(0, width=D)]
normal = r.rms(h, residual, gamma)
packed = a.quantize(normal)
logit = h.F(math.fsum(x * w for x, w in zip(normal, scalar_weights)))
probability = 1 / (1 + math.exp(-logit))
chunks = {}
values = {}
for role in ("gate", "up"):
    data = a.read(roles[role], 0, roles[role]["bytes"], "all512rows")
    chunks[role] = [(0, data)]
    row_bytes = roles[role]["bytes"] // F
    values[role] = [
        a.dot(data[i * row_bytes : (i + 1) * row_bytes], roles[role]["tag"], packed)
        for i in range(F)
    ]
hidden = [
    h.F(h.F(g / (1 + math.exp(-g))) * u) for g, u in zip(values["gate"], values["up"])
]
packed_hidden = a.quantize(hidden)
selected = (0, 1, D - 1)
shared = [0.0] * D
chunks["down"] = []
down_row_bytes = roles["down"]["bytes"] // D
for channel in selected:
    data = a.read(roles["down"], channel * down_row_bytes, down_row_bytes, [channel])
    chunks["down"].append((channel * down_row_bytes, data))
    shared[channel] = a.dot(data, roles["down"]["tag"], packed_hidden)
routed = [0.0] * D
for channel in selected:
    routed[channel] = -math.copysign(0.5, shared[channel])
merged = [h.F(math.fsum((rv, probability * sv))) for rv, sv in zip(routed, shared)]
final = [h.F(x + y) for x, y in zip(residual, merged)]
# Same fixed stage budgets as the existing actual quantized FFN and projection.
z_bound = 1e-5 + 1e-4 * abs(logit)
merge_bounds = [
    probability * (1e-3 + 3e-3 * abs(shared[ch]))
    + abs(shared[ch]) * z_bound / 4
    + 2**-20 * (1 + abs(merged[ch]) + abs(final[ch]))
    for ch in selected
]
merge_bound = max(merge_bounds)
out = h.Emit()
out.add(f"config.def @loomify.model.hidden_size = {D} : index")
for source, needle in (
    ("lib/programs/ffn/rms_routed.loom", "kernel.decl @llm.decoder.rmsnorm_active("),
    ("lib/programs/ffn/rms_routed.loom", "kernel.decl @llm.decoder.residual("),
    (
        "lib/programs/ffn/canonical_swiglu.loom",
        "template.decl @llm.ffn.canonical_swiglu(",
    ),
    ("lib/programs/projection/rows.loom", "template.decl @llm.projection.f32_rows("),
    ("lib/programs/qwen35moe/ffn.loom", "kernel.decl @loomify.qwen35moe.combine("),
):
    out.add(
        next(
            line
            for line in Path(source).read_text().splitlines()
            if line.startswith(needle)
        )
    )
tensors = [
    ("residual", capacity * D, "f32", 99.0),
    ("gamma", D, "f32", 0.0),
    ("scalar", D, "f32", 0.0),
    ("gate", roles["gate"]["bytes"], "i8", 0),
    ("up", roles["up"]["bytes"], "i8", 0),
    ("down", roles["down"]["bytes"], "i8", 0),
    ("count", 3, "i32", 0),
    ("normal", capacity * D, "f32", 99.0),
    ("shared", capacity * D, "f32", 99.0),
    ("logits", capacity, "f32", 99.0),
    ("routed", capacity * D, "f32", 99.0),
]
name = f"actual_shared_c{capacity}_a{active if active >= 0 else 'negative'}"
r.initialize(
    h,
    out,
    name,
    tensors,
    {"residual": residual * capacity, "routed": routed * capacity},
    {"gamma": [(0, gamma_bytes)], "scalar": [(0, scalar_bytes)]} | chunks,
)
out.lines.insert(
    len(out.lines) - 1,
    f"  %init_count = buffer.view %count[%origin] : buffer -> view<3xi32>\n  %init_active = scalar.constant {active} : i32\n  view.store %init_active, %init_count[0] : i32, view<3xi32>\n",
)
args = [t[0] for t in tensors]
out.command(
    name + ".actual",
    args,
    f"""  %C = index.constant {capacity} : index
  %one = index.constant 1 : index
  %D = index.constant {D} : index
  %F = index.constant {F} : index
  %gt = index.constant {roles["gate"]["tag"]} : index
  %ut = index.constant {roles["up"]["tag"]} : index
  %dt = index.constant {roles["down"]["tag"]} : index
  %GB = index.constant {roles["gate"]["bytes"]} : index
  %UB = index.constant {roles["up"]["bytes"]} : index
  %DB = index.constant {roles["down"]["bytes"]} : index
  %epsilon = scalar.constant 1.0e-6 : f32
  %origin = index.constant 0 : offset
  %gamma_view = buffer.view %gamma[%origin] : buffer -> view<{D}xf32>
  %scalar_view = buffer.view %scalar[%origin] : buffer -> view<1x{D}xf32>
  %gate_view = buffer.view %gate[%origin] : buffer -> view<[%GB]xi8>
  %up_view = buffer.view %up[%origin] : buffer -> view<[%UB]xi8>
  %down_view = buffer.view %down[%origin] : buffer -> view<[%DB]xi8>
  kernel.launch @llm.decoder.rmsnorm_active[%C,%D](%C,%D,%epsilon,%count,%residual,%gamma_view,%normal) : [index,index](index,index,f32,buffer,buffer,view<{D}xf32>,buffer)
  template.apply<@llm.ffn.canonical_swiglu>(%C,%D,%F,%gt,%ut,%dt,%GB,%UB,%DB,%count,%normal,%gate_view,%up_view,%down_view,%shared) : (index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%GB]xi8>,view<[%UB]xi8>,view<[%DB]xi8>,buffer)
  template.apply<@llm.projection.f32_rows>(%C,%D,%one,%count,%normal,%scalar_view,%logits) : (index,index,index,buffer,buffer,view<1x{D}xf32>,buffer)
  kernel.launch @loomify.qwen35moe.combine[%C](%count,%logits,%shared,%routed) : [index](buffer,buffer,buffer,buffer)
  kernel.launch @llm.decoder.residual[%C,%D](%D,%count,%routed,%residual) : [index,index](index,buffer,buffer,buffer)""",
)
for key, data in (
    ("normal", normal * valid + [0.0] * (D * (capacity - valid))),
    ("shared", shared * capacity),
    ("logits", [logit] * capacity),
    ("routed", merged * valid + routed * (capacity - valid)),
    ("residual", final * valid + residual * (capacity - valid)),
):
    r.blob_initializer(
        out, name + ".expected_" + key, [(0, struct.pack("<" + "f" * len(data), *data))]
    )
out.func(name + ".expected", args)
for key in ("normal", "shared", "logits", "routed", "residual"):
    out.add(f"  func.call @{name}.expected_{key}(%{key}) : (buffer)")
out.end()
r.BUDGETS.update(
    {
        "normal": (1e-5, 1e-4),
        "shared": (1e-3, 3e-3),
        "logits": (1e-5, 1e-4),
        "routed": (merge_bound, 0),
        "residual": (merge_bound, 0),
    }
)
r.scenario(
    h,
    out,
    name,
    tensors,
    ["normal", "shared", "logits", "routed", "residual"],
    selected={
        "shared": [row * D + ch for row in range(valid) for ch in selected],
        "logits": list(range(valid)),
    },
)
out.lines = [
    line
    for line in out.lines
    if "shared_inactive" not in line and "logits_inactive" not in line
]
(destination / "actual_shared.loom").write_text("".join(out.lines))
(destination / "oracle.json").write_text(
    json.dumps(
        {
            "layer": a.layer,
            "shared_roles": roles,
            "logit": logit,
            "sigmoid": probability,
            "selected": selected,
            "shared": [shared[i] for i in selected],
            "merged": [merged[i] for i in selected],
            "merge_bounds": merge_bounds,
            "global_merge_bound": merge_bound,
            "nonunit_gamma_range": r.numeric_range(gamma),
            "ranges": a.ranges,
            "stage_budgets": {
                "shared": [1e-3, 3e-3],
                "normal": [1e-5, 1e-4],
                "logits": [1e-5, 1e-4],
            },
        },
        indent=2,
    )
    + "\n"
)
