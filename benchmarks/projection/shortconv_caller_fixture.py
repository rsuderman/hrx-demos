#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Fixed LFM2 model-shaped complete shortconv3 boundary; native tools own timing.

The sparse independent Q4_K encoder and scalar recurrence are shared with the
maintained layer oracle. Both arms import production preparation/products and
shortconv3, including history commit; no device numerical implementation here.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.source_root, args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "lib/programs/projection/testing/matrix"))
    import fixtures
    import canonical_fixtures as h
    from real_assets import write_npy

    oracle = module(
        root / "lib/architectures/lfm2/testing/run_layer_validation.py", "lfm2_oracle"
    )
    R, K, T, stride = 128, 2048, 6144, 1152
    xs = [127 * 2.0 ** (-9 - r % 3) for r in range(R)]
    in_weight = b"".join(
        (oracle.block(12, c) + bytes(stride - 144)) * K for c in (1, 2, 0.5)
    )
    out_weight = (oracle.block(12, 1) + bytes(stride - 144)) * K
    assets = {
        "count": ("i32", struct.pack("<3i", R, 73, -91)),
        "epoch": ("i32", struct.pack("<5i", R, 0, 0, 0, 0)),
        "input": ("f32", b"".join(struct.pack("<f", x) * K for x in xs)),
        "iw": ("i8", in_weight),
        "ow": ("i8", out_weight),
        "cw": ("f32", struct.pack("<3f", 0.25, 0.5, 1.0) * K),
        "state": ("f32", struct.pack("<f", -991) * (2 * K)),
    }
    gold = {}
    history = []
    for arm in ("baseline", "candidate"):
        projected = lambda x: (
            h.f32(127 * h.f16(h.f32(x / 127))) if arm == "baseline" else h.f16(x)
        )
        hist, values = [0.0, 0.0], []
        for x in xs:
            b, c, raw = x, 2 * x, 0.5 * x
            current = h.f32(b * raw)
            convolution = h.f32(
                h.f32(h.f32(0.25 * hist[0]) + h.f32(0.5 * hist[1])) + current
            )
            values.append(projected(h.f32(c * convolution)))
            hist = [hist[1], current]
        gold[arm] = b"".join(struct.pack("<f", x) * K for x in values)
        history.append(b"".join(struct.pack("<f", x) * K for x in hist))
    assert history[0] == history[1]
    assets.update({arm + "_gold": ("f32", data) for arm, data in gold.items()})
    assets["state_gold"] = ("f32", history[0])
    records, sizes = {}, {}
    for name, (kind, data) in assets.items():
        item = 1 if kind == "i8" else 4
        size = len(data) // item
        canary = (
            bytes([87]) * 16
            if kind == "i8"
            else struct.pack("<i" if kind == "i32" else "<f", -991) * 4
        )
        path = out / (name + ".npy")
        write_npy(
            path,
            canary + data + canary,
            {"i8": "|i1", "i32": "<i4", "f32": "<f4"}[kind],
            size + 32 // item,
        )
        records[name] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "payload_bytes": len(data),
        }
        sizes[name] = (kind, size)
    sizes["output"] = ("f32", R * K)
    names = list(sizes)
    sig = ",".join("%" + n + ":buffer" for n in names)
    ops = ",".join("%" + n for n in names)
    types = ",".join(f"tensor<{sizes[n][1]}x{sizes[n][0]}>" for n in names)
    source = h.fixture_config(tokens=R)
    source += """template.decl @llm.projection.canonical_rows(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)
template.decl @llm.projection.matrix(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)
command.decl @llm.convolution.shortconv3(%C:index,%history:offset,%control:offset) launch(%count:buffer,%epoch:buffer,%bcx:buffer,%weight:buffer,%state:buffer,%output:buffer)
"""
    source += f"func.def @noop({sig}) {{ func.return }}\n"
    for arm in ("baseline", "candidate"):
        product = "canonical_rows" if arm == "baseline" else "matrix"
        body = f""" %C=index.constant {R}:index
 %K=index.constant {K}:index
 %T=index.constant {T}:index
 %tag=index.constant 12:index
 %IB=index.constant {len(in_weight)}:index
 %OB=index.constant {len(out_weight)}:index
 %zero=index.constant 0:offset
 %ib=index.constant {R*T*4}:offset
 %ob=index.constant {R*K*4}:offset
 %bcx=buffer.alloca<global> align(256) %ib:buffer
 %convolved=buffer.alloca<global> align(256) %ob:buffer
 %iv=buffer.view %iw[%zero]:buffer -> view<[%IB]xi8>
 %ov=buffer.view %ow[%zero]:buffer -> view<[%OB]xi8>
 template.apply<@llm.projection.{product}>(%C,%K,%T,%tag,%IB,%count,%input,%iv,%bcx):(index,index,index,index,index,buffer,buffer,view<[%IB]xi8>,buffer)
 command.launch @llm.convolution.shortconv3[%C,%zero,%zero](%count,%epoch,%bcx,%cw,%state,%convolved):[index,offset,offset](buffer,buffer,buffer,buffer,buffer,buffer)
 template.apply<@llm.projection.{product}>(%C,%K,%K,%tag,%OB,%count,%convolved,%ov,%output):(index,index,index,index,index,buffer,buffer,view<[%OB]xi8>,buffer)
"""
        source += f"command.def @{arm}() launch({sig}) {{\n{body} command.return\n}}\n"
        source += f"check.scenario @{arm}_case {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
        for name, (kind, size) in sizes.items():
            item = 1 if kind == "i8" else 4
            n = 16 // item
            if name == "output":
                source += f" %{name}_owner=check.generate.fill value(-991.0):tensor<{size+2*n}xf32>\n"
            else:
                source += f' %{name}_owner=check.file.read.npy path("{records[name]["path"]}"):tensor<{size+2*n}x{kind}>\n'
            source += f" %{name}=check.tensor.view %{name}_owner offset(16):tensor<{size+2*n}x{kind}> -> tensor<{size}x{kind}>\n"
            for edge, offset in (("head", 0), ("tail", 16 + size * item)):
                source += f" %{name}_{edge}=check.tensor.view %{name}_owner offset({offset}):tensor<{size+2*n}x{kind}> -> tensor<{n}x{kind}>\n"
        source += f" check.compare<@{arm},@noop>({ops}):({types}) -> () {{\n"
        for name, (kind, size) in sizes.items():
            item = 1 if kind == "i8" else 4
            n = 16 // item
            if name in ("state", "output"):
                expected = "state_gold" if name == "state" else arm + "_gold"
                source += f" check.expect.approximate actual(%{name}) expected(%{expected}) atol(0.0001) rtol(0.0005) nan(same):tensor<{size}xf32>,tensor<{size}xf32>\n"
                for edge in ("head", "tail"):
                    source += f" check.expect.bitwise actual(%{name}_{edge}) expected(%{name}_{edge}):tensor<{n}x{kind}>\n"
            else:
                source += f" check.expect.bitwise actual(%{name}_owner) expected(%{name}_owner):tensor<{size+2*n}x{kind}>\n"
        source += " }\n }\n check.return\n}\n"
        source += f"check.benchmark<@{arm}_case> @bench_{arm}\n"
    source += "check.benchmark<@baseline_case> @bench_baseline_control\n"
    (out / "checks.loom").write_text(source)
    reads = R * K * 4 + len(in_weight) + len(out_weight) + K * 3 * 4
    ring = 7
    assert ring * reads >= 64 * 1024 * 1024
    manifest = {
        "case": {
            "id": "lfm2_shortconv3",
            "architecture": "lfm2",
            "rows": R,
            "input_width": K,
            "storage_rows": R,
            "streaming_ring_count": ring,
            "boundary": "Normalized F32 through complete B/C/X preparation and projection, production shortconv3 compute+history commit, and complete output preparation/projection.",
            "provenance": "Actual cached LFM2-1.2B layer0 H2048/in6144/Q4_K12/out2048/Q4_K12, GGUF sha55175400e3f509a9616227afeffd58d87e80b9f628a5d3d54ada884d85221fed; independently encoded sparse payload and nonconstant rows; reset epoch each timed invocation.",
        },
        "assets": records,
        "logical_input_read_bytes_per_ring": reads,
        "streaming_actual_read_bytes_lower_bound": ring * reads,
        "oracle": "Maintained independent LFM2 sparse encoder and scalar recurrence; canonical Q8 scale rounding versus selected F16 policy, same fixed tolerance. History exact structure/guard and original immutable count/epoch/weights.",
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
