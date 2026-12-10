#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F32 stage oracles, synthetic or sampled immutable GGUF rows.

Default: HELPERS... OUTPUT. For real inputs add --facts=ASSET_CONTRACT.json;
all generated checks and sampled data must remain outside the source checkout.
"""

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(values, fmt="f"):
    return struct.pack("<" + fmt * len(values), *values)


def decoded(wire, tag, nv, F):
    result = []
    for start in range(0, len(wire), 36 if tag == 40 else 34):
        block = wire[start : start + (36 if tag == 40 else 34)]
        if tag == 40:
            for s in range(4):
                codes = block[4 + s * 8 : 12 + s * 8]
                for code in [c & 15 for c in codes] + [c >> 4 for c in codes]:
                    result.append(
                        struct.unpack("<f", packed([nv.decoded(block[s], code)], "I"))[
                            0
                        ]
                    )
        else:
            scale = struct.unpack("<e", block[:2])[0]
            result += [F(v * scale) for v in struct.unpack("<32b", block[2:])]
    return result


def codec_checks(out, h, raw):
    # Six independent Q8 blocks over three rows, each shifted by eight bytes.
    scales = [0.00137, -0.00219, 2**-24, 65504.0, 0.0, -0.0]
    wire = bytearray(bytes(8))
    expected = []
    for block, value in enumerate(scales):
        scale = h.H(value)
        codes = [(-128, -127, -1, 0, 1, 126, 127)[(j + block) % 7] for j in range(32)]
        wire.extend(packed([scale], "e"))
        wire.extend(c % 256 for c in codes)
        expected.extend(h.F(c * scale) for c in codes)
    raw.blob_initializer(out, "q8_exact.weight", [(0, bytes(wire))])
    raw.blob_initializer(out, "q8_exact.reference", [(0, packed(expected))])
    out.add(
        """func.decl @ggml.q8_0.values32(%w:buffer,%row:offset,%group:index) -> (vector<32xf32>)
    kernel.def @q8_exact.kernel() {
      %one=index.constant 1:index
      %threads=index.constant 32:index
      kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one):index
    } launch(%weight:buffer,%output:buffer) {
      %tid=kernel.workitem.id<x>:index
      %six=index.constant 6:index
      %live=index.cmp ult,%tid,%six:index
      scf.if %live {
        %block=index.assume %tid [range(%tid,0,5)]:index
        %two=index.constant 2:index
        %row=index.div %block,%two:index
        %group=index.rem %block,%two:index
        %stride=index.constant 68:offset
        %shift=index.constant 8:offset
        %delta=index.scale %row,%stride:index,offset -> offset
        %at=index.add %shift,%delta:offset
        %v=func.call @ggml.q8_0.values32(%weight,%at,%group):(buffer,offset,index) -> (vector<32xf32>)
        %origin=index.constant 0:offset
        %zero=index.constant 0:index
        %out=buffer.view %output[%origin]:buffer -> view<6x32xf32>
        vector.store %v,%out[%block,%zero]:vector<32xf32>,view<6x32xf32>
      }
      kernel.return
    }"""
    )
    aa = ["weight", "output"]
    out.func("q8_exact.init", aa)
    out.add("  func.call @q8_exact.weight(%weight):(buffer)")
    out.end()
    out.func("q8_exact.expected", aa)
    out.add("  func.call @q8_exact.reference(%output):(buffer)")
    out.end()
    out.command(
        "q8_exact.actual",
        aa,
        "  kernel.launch @q8_exact.kernel(%weight,%output):(buffer,buffer)",
    )
    out.scenario(
        "q8_exact",
        [("weight", len(wire), "i8", 99), ("output", 192, "f32", -99.0)],
        ["output"],
    )


def main():
    args = [a for a in sys.argv[1:-1] if not a.startswith("--facts=")]
    paths = {Path(p).name: p for p in args}
    h = load(paths["fixtures.py"], "helpers")
    raw = load(paths["real_weight_fixtures.py"], "raw")
    nv = load(paths["nvfp4_fixtures.py"], "nv")
    facts = next(
        (
            json.loads(Path(a.split("=", 1)[1]).read_text())
            for a in sys.argv
            if a.startswith("--facts=")
        ),
        None,
    )
    records = []
    out = h.Emit(model_width=2304)
    codec_checks(out, h, raw)
    out.add(
        """kernel.decl @llm.platform.experts.situ_gate_up_decode() launch(%nv:i1,%raw:i1,%count:buffer,%ids:buffer,%input:buffer,%outer:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.platform.experts.situ_down_decode() launch(%nv:i1,%count:buffer,%ids:buffer,%input:buffer,%outer:buffer,%weight:buffer,%output:buffer)"""
    )
    cases = [
        (layer, tag, stage)
        for layer, tag in (
            [(0, 40), (19, 40), (20, 8), (23, 8)] if facts else [(0, 40), (20, 8)]
        )
        for stage in ("gate_up", "down")
    ]
    for layer, tag, stage in cases:
        K = 2304 if stage == "gate_up" else 1152
        N = 2304
        stride = K // (64 if tag == 40 else 32) * (36 if tag == 40 else 34)
        name = f'decode_{"actual" if facts else "synthetic"}_l{layer}_tag{tag}_{stage}'
        selected = [127, 63, 0, 63, 127, 0, -1, 128]
        rows = (
            [0, 575, 1151, 1152, 1727, 2303] if stage == "gate_up" else [0, 1151, 2303]
        )
        chunks = []
        weights = {}
        outer = [math.nan] * 128
        if facts:
            binding = next(
                b
                for b in facts["bindings"]
                if b["layer"] == layer and b["role"] == "expert_" + stage
            )
            assert binding["type"] == tag and binding["dimensions"] == [K, 2304, 128]
            with open(facts["asset"], "rb") as f:
                if tag == 40:
                    scale = next(
                        b
                        for b in facts["bindings"]
                        if b["layer"] == layer
                        and b["role"] == "expert_" + stage + "_scale"
                    )
                    f.seek(facts["data_start"] + scale["offset"])
                    outer = list(struct.unpack("<128f", f.read(512)))
                for expert in (0, 63, 127):
                    for row in rows:
                        at = (expert * N + row) * stride
                        f.seek(facts["data_start"] + binding["offset"] + at)
                        wire = f.read(stride)
                        assert len(wire) == stride
                        chunks.append((at, wire))
                        weights[expert, row] = decoded(wire, tag, nv, h.F)
        else:
            for expert in (0, 63, 127):
                outer[expert] = h.F((expert % 7 + 1) / 4)
                for row in rows:
                    wire = bytearray()
                    for b in range(K // (64 if tag == 40 else 32)):
                        if tag == 40:
                            wire.extend(
                                [24 + (b + row + expert + s) % 8 for s in range(4)]
                            )
                            wire.extend(
                                ((i + b + row) % 16)
                                | (((15 - i + expert + b) % 16) << 4)
                                for i in range(32)
                            )
                        else:
                            wire.extend(
                                packed([h.H(0.00137 * (1 + (b + row) % 3))], "e")
                            )
                            wire.extend(
                                (i * 7 + b + row + expert) % 256 for i in range(32)
                            )
                    chunks.append(((expert * N + row) * stride, bytes(wire)))
                    weights[expert, row] = decoded(wire, tag, nv, h.F)
        # Deliberately full F32 activations, including values not exact in F16.
        inputs = [
            h.F(((i * 3) % 19 - 9) / 37.03)
            for i in range(K * (8 if stage == "down" else 1))
        ]
        values = []
        ref_chunks = []
        sample_indices = []
        for slot, expert in enumerate(selected):
            for row in rows:
                idx = slot * N + row
                value = (
                    0.0
                    if expert < 0 or expert >= 128
                    else h.F(
                        math.fsum(
                            inputs[(slot * K if stage == "down" else 0) + c]
                            * weights[expert, row][c]
                            for c in range(K)
                        )
                        * (outer[expert] if tag == 40 else 1)
                    )
                )
                values.append(value)
                ref_chunks.append((idx * 4, packed([value])))
                sample_indices.append(idx)
        finite_scales = [v for v in outer if math.isfinite(v)]
        records.append(
            dict(
                scenario=name,
                tag=tag,
                layer=layer,
                stage=stage,
                sample_indices=sample_indices,
                expected=values,
                outer_scale_min=min(finite_scales) if finite_scales else None,
                outer_scale_max=max(finite_scales) if finite_scales else None,
            )
        )
        for key, data in [
            ("count", packed([1, 0, 0], "i")),
            ("ids", packed(selected, "i")),
            ("input", packed(inputs)),
            ("outer", packed(outer)),
        ]:
            raw.blob_initializer(out, name + "." + key, [(0, data)])
        raw.blob_initializer(out, name + ".weight", chunks)
        raw.blob_initializer(out, name + ".reference", ref_chunks)
        aa = ["count", "ids", "input", "outer", "weight", "output"]
        out.func(name + ".init", aa)
        for key in aa[:-1]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", aa)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        body = f"  %nv=scalar.constant {str(tag==40).lower()}:i1\n"
        if stage == "gate_up":
            body += "  %raw=scalar.constant true:i1\n"
        body += (
            f"  kernel.launch @llm.platform.experts.situ_{stage}_decode(%nv,"
            + ("%raw," if stage == "gate_up" else "")
            + "%count,%ids,%input,%outer,%weight,%output):(i1,"
            + ("i1," if stage == "gate_up" else "")
            + "buffer,buffer,buffer,buffer,buffer,buffer)"
        )
        out.command(name + ".actual", aa, body)
        sizes = [
            ("count", 12, "i8", 99),
            ("ids", 32, "i8", 99),
            ("input", len(inputs) * 4, "i8", 99),
            ("outer", 512, "i8", 99),
            ("weight", 128 * N * stride, "i8", 99),
            ("output", 8 * N, "f32", -99.0),
        ]
        before = len(out.lines)
        out.scenario(
            name,
            sizes,
            ["output"],
            approx={"output": (5e-4, 2e-3) if stage == "gate_up" else (1e-4, 5e-4)},
        )
        extra = []
        for line in out.lines[before:]:
            if line.startswith("    check.compare<"):
                for i, idx in enumerate(sample_indices):
                    extra.append(
                        f"    %sample{i}=check.tensor.view %output offset({4*idx}):tensor<{8*N}xf32> -> tensor<1xf32>"
                    )
            if "check.expect.approximate actual(%output)" in line:
                for i in range(len(sample_indices)):
                    atol, rtol = (5e-4, 2e-3) if stage == "gate_up" else (1e-4, 5e-4)
                    if i // len(rows) >= 6:
                        extra.append(
                            f"      check.expect.bitwise actual(%sample{i}) expected(%sample{i}):tensor<1xf32>"
                        )
                    else:
                        extra.append(
                            f"      check.expect.approximate actual(%sample{i}) expected(%sample{i}) atol({atol}) rtol({rtol}) nan(same):tensor<1xf32>,tensor<1xf32>"
                        )
            else:
                extra.append(line)
        out.lines[before:] = extra
        out.add(f"check.benchmark<@{name}> @bench_{name}")
    Path(sys.argv[-1]).write_text("".join(out.lines))
    for arg in sys.argv:
        if arg.startswith("--oracle-output="):
            Path(arg.split("=", 1)[1]).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
