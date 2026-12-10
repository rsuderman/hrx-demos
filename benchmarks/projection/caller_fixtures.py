#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Author bounded caller hot regions with external, independent NPY operands.

This generates checks/subjects, never a clock or device observation. Large
model-shaped payloads stay outside source and avoid megabytes of literal IR.
"""

import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    helpers = args.source_root / "lib/programs/projection/testing/matrix"
    sys.path.insert(0, str(helpers))
    # The parent testing package has another fixtures.py command-line tool.
    # Bind this operation's helper before its imports add that parent directory.
    import fixtures
    import canonical_fixtures as h
    import codec_tile_fixtures as codecs
    from real_assets import write_npy

    case = next(
        case
        for case in json.loads(
            Path(__file__).with_name("caller_cases.json").read_text()
        )["cases"]
        if case["id"] == args.case
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    R, K, S = case["rows"], case["input_width"], case["storage_rows"]
    assert R == 128 and S >= R and sys.byteorder == "little"
    # Each32 has unique max127, integer sum100 and an exact power-of-two
    # Q8 scale/sum. Nonconstant256-block scales prevent constant-Q6 cancellation.
    codes = [127, -27] + [v for i in range(1, 16) for v in (i, -i)]
    inputs = [
        [
            code * 2.0 ** (-10 + r % 3 + (b // 8) % 3 + b % 2)
            for b in range(K // 32)
            for code in codes
        ]
        for r in range(R)
    ]
    assert all(h.f16(x) == x for row in inputs for x in row)
    gdn = case["architecture"] == "qwen35_gdn"
    legacy_inputs = None
    if gdn:
        raw = [0.5, 0.75, 1.25, 2.0] * (K // 4)
        inverse = h.f32(1 / math.sqrt(h.f32(1.59375 + h.f32(1e-6))))
        inputs, legacy_inputs, gates = [], [], []
        for r in range(R):
            normal, legacy, zrow = [], [], []
            for head in range(K // 128):
                z = 0.5 + ((r + head) % 5) / 4
                gate = h.f32(z / (1 + math.exp(-z)))
                values = [
                    h.f32(h.f32(x * inverse) * gate) for x in (0.5, 0.75, 1.25, 2.0)
                ]
                scale = h.f16(h.f32(values[-1] / 127))
                normal.extend(values * 32)
                legacy.extend([h.f32(q * scale) for q in (32, 48, 79, 127)] * 32)
                zrow.extend([z] * 128)
            inputs.append(normal)
            legacy_inputs.append(legacy)
            gates.extend(zrow)
    buffers, records, goldens = [], {}, {}

    def asset(role, kind, values, guard=True):
        values = (
            bytes(values)
            if kind == "i8"
            else array.array({"i32": "i", "f32": "f"}[kind], values).tobytes()
        )
        item = 1 if kind == "i8" else 4
        size = len(values) // item
        canary = (
            bytes([87]) * 16
            if kind == "i8"
            else struct.pack("<i" if kind == "i32" else "<f", -991) * 4
        )
        data = canary + values + canary if guard else values
        path = output / (role + ".npy")
        write_npy(
            path,
            data,
            {"i8": "|i1", "i32": "<i4", "f32": "<f4"}[kind],
            len(data) // item,
        )
        records[role] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "payload_bytes": len(values),
        }
        buffers.append((role, kind, size, guard, path))

    asset("count", "i32", [R, 73, -91])
    asset(
        "input",
        "f32",
        (raw * R if gdn else [x for row in inputs for x in row])
        + [0.0] * ((S - R) * K),
    )
    if gdn:
        asset("z", "f32", gates + [0.0] * ((S - R) * K))
        asset("gamma", "f32", [1.0] * 128)
    # Ordinary matrix stages both operands to half. GDN's F32 normalization
    # output is deliberately not exact on that grid; its old Q8 oracle below
    # instead retains quantized integer codes times stored half metadata.
    product_patterns, legacy_goldens = {}, {}
    for number, (role, N, tag) in enumerate(case["operands"]):
        wire, logical = codecs.weights(tag, K, 16)
        stride = len(wire) // 16
        rotation = (number * 5) % 16
        wire = wire[rotation * stride :] + wire[: rotation * stride]
        logical = logical[rotation:] + logical[:rotation]
        asset(role + "_weight", "i8", wire * (N // 16))
        product_patterns[role] = [
            [
                h.f32(math.fsum(h.f16(x) * h.f16(w) for x, w in zip(row, channel)))
                for channel in logical
            ]
            for row in inputs
        ]
        goldens[role] = [
            v for pattern in product_patterns[role] for v in pattern * (N // 16)
        ]
        goldens[role] += [-991.0] * ((S - R) * N)
        if gdn:
            legacy_goldens[role] = [
                h.f32(math.fsum(x * w for x, w in zip(row, channel)))
                for row in legacy_inputs
                for channel in logical
            ]
            legacy_goldens[role] = [
                v
                for r in range(R)
                for v in legacy_goldens[role][r * 16 : (r + 1) * 16] * (N // 16)
            ] + [-991.0] * ((S - R) * N)
    if case["architecture"] in ("gemma3", "gemma4"):
        N = case["operands"][0][1]
        goldens["active"] = [
            h.f32(
                0.5
                * g
                * (1 + math.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g**3)))
                * u
            )
            for gates, ups in zip(product_patterns["gate"], product_patterns["up"])
            for g, u in zip(gates * (N // 16), ups * (N // 16))
        ]
    for role, values in goldens.items():
        asset(role + "_gold", "f32", values, guard=False)
        if gdn:
            asset(role + "_baseline_gold", "f32", legacy_goldens[role], guard=False)
    # Output owners are generated independently from the golden operand files.
    for role, values in goldens.items():
        buffers.append((role, "f32", len(values), True, None))
    signatures = ",".join("%" + role + ":buffer" for role, *_ in buffers)
    operands = ",".join("%" + role for role, *_ in buffers)
    types = ",".join(f"tensor<{size}x{kind}>" for _, kind, size, *_ in buffers)
    declarations = """template.decl @llm.projection.matrix_pair(%C:index,%K:index,%LN:index,%RN:index,%lt:index,%rt:index,%LB:index,%RB:index,%count:buffer,%input:buffer,%lw:view<[%LB]xi8>,%rw:view<[%RB]xi8>,%left:buffer,%right:buffer)
template.decl @llm.projection.matrix(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)
template.decl @llm.projection.matrix_qkv(%C:index,%K:index,%Q:index,%KV:index,%qt:index,%kt:index,%vt:index,%QB:index,%KB:index,%VB:index,%count:buffer,%input:buffer,%qw:view<[%QB]xi8>,%kw:view<[%KB]xi8>,%vw:view<[%VB]xi8>,%q:buffer,%k:buffer,%v:buffer)
template.decl @llm.projection.pack_input(%policy:index,%launch:index,%capacity:index,%width:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer)
template.decl @llm.projection.project_packed(%policy:index,%tag:index,%launch:index,%capacity:index,%width:index,%columns:index,%bytes:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.bulk_prepared(%policy:index,%launch:index,%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
kernel.decl @gemma3_geglu(%C:index,%F:index) launch(%width:index,%count:buffer,%gate:buffer,%up:buffer,%output:buffer)
kernel.decl @gemma3_ffn_consumer_count(%C:index) launch(%logical:index,%original:buffer,%checked:buffer)
kernel.decl @gemma4_geglu(%C:index,%F:index) launch(%rows:index,%width:index,%count:buffer,%gate:buffer,%up:buffer,%output:buffer)
"""
    source = h.fixture_config(tokens=S)
    if gdn:
        source += "config.def @qwen.model.gdn_width = 2048 : index\nconfig.def @qwen.model.gdn_head_size = 128 : index\nconfig.def @qwen.model.gdn_value_heads = 16 : index\nconfig.def @qwen.model.gdn_divisor = 128.0 : f32\n"
    source += f"config.def @loomify.model.hidden_size = {K} : index\n"
    declarations += """template.decl @llm.projection.dense(%arithmetic:index,%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)
kernel.decl @qwen38_gdn_norm_gate_prefill(%C:index) launch(%capacity:index,%epsilon:f32,%raw:buffer,%gamma:buffer,%gate:buffer,%output:buffer)
kernel.decl @qwen38_gdn_norm_gate_q8_prefill(%C:index) launch(%capacity:index,%epsilon:f32,%raw:buffer,%gamma:buffer,%gate:buffer,%output:buffer)
"""
    source += declarations + f"func.def @noop({signatures}) {{ func.return }}\n"
    for arm in ("baseline", "candidate"):
        body = f" %C=index.constant {R}:index\n %K=index.constant {K}:index\n %S=index.constant {S}:index\n %zindex=index.constant 0:index\n %o=index.constant 0:offset\n %one=index.constant 1:index\n %dynamic=scalar.constant -1:i32\n"
        for role, N, tag in case["operands"]:
            B = records[role + "_weight"]["payload_bytes"]
            body += f" %{role}N=index.constant {N}:index\n %{role}T=index.constant {tag}:index\n %{role}B=index.constant {B}:index\n %{role}W=buffer.view %{role}_weight[%o]:buffer->view<[%{role}B]xi8>\n"
        consumer = "%count"
        if case["architecture"] == "gemma3" and arm == "candidate":
            body += " %cb=index.constant 12:offset\n %checked=buffer.alloca<global> align(256) %cb:buffer\n kernel.launch @gemma3_ffn_consumer_count[%C](%C,%count,%checked):[index](index,buffer,buffer)\n"
            consumer = "%checked"
        if gdn:
            body += f" %norm_bytes=index.constant {S*K*4}:offset\n %normal=buffer.alloca<global> align(256) %norm_bytes:buffer\n %epsilon=scalar.constant 9.9999999747524271e-7:f32\n"
            norm = (
                "qwen38_gdn_norm_gate_q8_prefill"
                if arm == "baseline"
                else "qwen38_gdn_norm_gate_prefill"
            )
            body += f" kernel.launch @{norm}[%C](%S,%epsilon,%input,%gamma,%z,%normal):[index](index,f32,buffer,buffer,buffer,buffer)\n"
            if arm == "baseline":
                body += " template.apply<@llm.projection.project_packed>(%one,%singleT,%C,%S,%K,%singleN,%singleB,%zindex,%dynamic,%o,%count,%normal,%singleW,%single):(index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%singleB]xi8>,buffer)\n"
            else:
                body += " template.apply<@llm.projection.dense>(%one,%C,%K,%singleN,%singleT,%singleB,%count,%normal,%singleW,%single):(index,index,index,index,index,index,buffer,buffer,view<[%singleB]xi8>,buffer)\n"
        elif arm == "baseline" and case["architecture"] != "gemma4":
            body += f" %packed_bytes=index.constant {S*K//128*144}:offset\n %packed=buffer.alloca<global> align(256) %packed_bytes:buffer\n"
            body += " template.apply<@llm.projection.pack_input>(%one,%C,%S,%K,%zindex,%dynamic,%o,%count,%input,%packed):(index,index,index,index,index,i32,offset,buffer,buffer,buffer)\n"
            for role, _, _ in case["operands"]:
                if case["architecture"] == "qwen35":
                    body += f" template.apply<@llm.projection.project_packed>(%one,%{role}T,%C,%S,%K,%{role}N,%{role}B,%zindex,%dynamic,%o,%count,%packed,%{role}W,%{role}):(index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%{role}B]xi8>,buffer)\n"
                else:
                    body += f" template.apply<@llm.projection.bulk_prepared>(%one,%C,%S,%K,%{role}N,%{role}T,%{role}B,%dynamic,%o,%count,%input,%packed,%{role}W,%{role}):(index,index,index,index,index,index,index,i32,offset,buffer,buffer,buffer,view<[%{role}B]xi8>,buffer)\n"
        elif arm == "baseline":
            for role, _, _ in case["operands"]:
                body += f" template.apply<@llm.projection.matrix>(%C,%K,%{role}N,%{role}T,%{role}B,%count,%input,%{role}W,%{role}):(index,index,index,index,index,buffer,buffer,view<[%{role}B]xi8>,buffer)\n"
        elif case["architecture"] == "qwen35":
            body += " template.apply<@llm.projection.matrix_qkv>(%C,%K,%queryN,%keyN,%queryT,%keyT,%valueT,%queryB,%keyB,%valueB,%count,%input,%queryW,%keyW,%valueW,%query,%key,%value):(index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%queryB]xi8>,view<[%keyB]xi8>,view<[%valueB]xi8>,buffer,buffer,buffer)\n"
        else:
            body += " template.apply<@llm.projection.matrix_pair>(%C,%K,%gateN,%upN,%gateT,%upT,%gateB,%upB,%count,%input,%gateW,%upW,%gate,%up):(index,index,index,index,index,index,index,index,buffer,buffer,view<[%gateB]xi8>,view<[%upB]xi8>,buffer,buffer)\n"
        if case["architecture"] == "gemma3":
            body += f" kernel.launch @gemma3_geglu[%C,%gateN](%gateN,{consumer},%gate,%up,%active):[index,index](index,buffer,buffer,buffer,buffer)\n"
        elif case["architecture"] == "gemma4":
            body += " kernel.launch @gemma4_geglu[%C,%gateN](%C,%gateN,%count,%gate,%up,%active):[index,index](index,index,buffer,buffer,buffer,buffer)\n"
        source += (
            f"command.def @{arm}() launch({signatures}) {{\n{body} command.return\n}}\n"
        )
        source += f"check.scenario @{arm}_case {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
        for role, kind, size, guard, path in buffers:
            n = 16 // (1 if kind == "i8" else 4)
            if path:
                source += f' %{role}_owner=check.file.read.npy path("{path}"):tensor<{size+2*n if guard else size}x{kind}>\n'
            else:
                source += f" %{role}_owner=check.generate.fill value(-991.0):tensor<{size+2*n}x{kind}>\n"
            if guard:
                source += f" %{role}=check.tensor.view %{role}_owner offset(16):tensor<{size+2*n}x{kind}>->tensor<{size}x{kind}>\n"
                source += f" %{role}_head=check.tensor.view %{role}_owner offset(0):tensor<{size+2*n}x{kind}>->tensor<{n}x{kind}>\n"
                source += f" %{role}_tail=check.tensor.view %{role}_owner offset({16+size*(1 if kind=='i8' else 4)}):tensor<{size+2*n}x{kind}>->tensor<{n}x{kind}>\n"
            else:
                source += f" %{role}=check.tensor.view %{role}_owner offset(0):tensor<{size}x{kind}>->tensor<{size}x{kind}>\n"
        source += f" check.compare<@{arm},@noop>({operands}):({types})->() {{\n"
        for role, kind, size, guard, _ in buffers:
            n = 16 // (1 if kind == "i8" else 4)
            if role in goldens:
                gold = role + (
                    "_baseline_gold" if gdn and arm == "baseline" else "_gold"
                )
                source += f" check.expect.approximate actual(%{role}) expected(%{gold}) atol(0.0001) rtol(0.0005) nan(same):tensor<{size}xf32>,tensor<{size}xf32>\n"
                for edge in ("head", "tail"):
                    source += f" check.expect.bitwise actual(%{role}_{edge}) expected(%{role}_{edge}):tensor<{n}xf32>\n"
            else:
                source += f" check.expect.bitwise actual(%{role}_owner) expected(%{role}_owner):tensor<{size+2*n if guard else size}x{kind}>\n"
        source += " }\n }\n check.return\n}\n"
        source += f"check.benchmark<@{arm}_case> @bench_{arm}\n"
    source += "check.benchmark<@baseline_case> @bench_baseline_control\n"
    (output / "checks.loom").write_text(source.replace("->", " -> "))
    read_bytes = R * K * 4 + sum(
        records[role + "_weight"]["payload_bytes"] for role, _, _ in case["operands"]
    )
    if gdn:
        read_bytes += R * K * 4 + 128 * 4
    assert read_bytes * case["streaming_ring_count"] >= 64 * 1024 * 1024
    manifest = {
        "case": case,
        "assets": records,
        "logical_input_read_bytes_per_ring": read_bytes,
        "streaming_actual_read_bytes_lower_bound": read_bytes
        * case["streaming_ring_count"],
        "oracle": "Independent decoded logical weights and exact-Q8/F16 dyadic inputs, F32 products and host tanh-GeGLU; no device goldens.",
        "source_sha256": hashlib.sha256(
            (output / "checks.loom").read_bytes()
        ).hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
