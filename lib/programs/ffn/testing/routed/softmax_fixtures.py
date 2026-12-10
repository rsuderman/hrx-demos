#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent selected-logit softmax4 witnesses; no device-derived references.

Usage: softmax_fixtures.py HELPERS REAL_HELPERS OUTPUT MODE CAPACITY [FACTS LAYER]
Actual fullK dot ID margins use gamma128*L1; weight tolerance reuses the existing
routed softmax policy (atol2e-5/rtol1e-4). Inputs and margins freeze before GPU.
"""

import hashlib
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


def packed(values, code="f"):
    return struct.pack("<" + code * len(values), *values)


def emit(h, raw, destination, mode, C, facts=None, layer=0):
    corrected = mode == "probability_corrected"
    D, X, T = (2560, 64, 6) if corrected else (2880, 32, 4)
    out = h.Emit(model_width=D, experts=X, fanout=T)
    args = ["count", "input", "router", "bias", "ids", "weights"]
    out.add(
        "kernel.decl @routed.fixed_softmax4(%C:index) launch(%C:index,%input:buffer,%router:buffer,%count:buffer,%bias:buffer,%ids:buffer,%weights:buffer)"
    )
    out.add(
        "template.decl @llm.routing.softmax_bias_top4(%C:index,%D:index,%X:index,%T:index,%count:view<3xi32>,%input:view<[%C]x[%D]xf32>,%router:view<[%X]x[%D]xf32>,%bias:view<[%X]xf32>,%ids:view<[%C]x[%T]xi32>,%weights:view<[%C]x[%T]xf32>)"
    )
    if corrected:
        out.add(
            "kernel.decl @llm.routing.softmax_bias_topk(%C:index,%X:index,%D:index,%T:index) launch(%C:index,%X:index,%D:index,%T:index,%input:buffer,%router:buffer,%bias:buffer,%count:buffer,%ids:buffer,%weights:buffer)"
        )
    actual = mode == "actual"
    receipt = {"mode": mode, "C": C, "layer": layer, "margins": []}
    if actual:
        records = facts["tensors"]
        records = (
            records if isinstance(records, dict) else {v["name"]: v for v in records}
        )
        records = [
            records[f"blk.{layer}.ffn_gate_inp.{suffix}"]
            for suffix in ("weight", "bias")
        ]
        assert records[0]["tag"] == records[1]["tag"] == 0
        assert records[0]["dims"] == [D, X, 1, 1] and records[0]["bytes"] == D * X * 4
        assert records[1]["dims"] == [X, 1, 1, 1] and records[1]["bytes"] == X * 4
        source = Path(facts["source_asset"])
        assert source.stat().st_size == facts["file_size"]
        blobs = []
        with source.open("rb") as stream:
            for record in records:
                stream.seek(record["offset"])
                blob = stream.read(record["bytes"])
                assert len(blob) == record["bytes"]
                blobs.append(blob)
        matrix = [
            list(struct.unpack_from("<" + "f" * D, blobs[0], e * D * 4))
            for e in range(X)
        ]
        actual_bias = list(struct.unpack("<" + "f" * X, blobs[1]))
        receipt.update(
            source=str(source),
            records=records,
            hashes=[hashlib.sha256(v).hexdigest() for v in blobs],
        )
    for A in tuple(dict.fromkeys((-1, 0, 1, C - 1, C, C + 1))):
        for pattern in (
            (0,) if actual else (0, 1, 2, 3, 4) if mode == "fixed" else (0, 1)
        ):
            name = f"softmax_{mode}_c{C}_a{A if A>=0 else 'negative'}_p{pattern}"
            b = (
                actual_bias
                if actual
                else [h.F((e % 3 - 1) / 64) if pattern == 1 else 0.0 for e in range(X)]
            )
            inputs, logits, ids, weights, chunks = [], [], [], [], []
            if corrected:
                b = (
                    [-3.2e38] * X
                    if pattern == 0
                    else [0.5 if e == X - 1 else 0.0 for e in range(X)]
                )
                matrix = [
                    [(X - e) / 16 if k == 0 else 0.0 for k in range(D)]
                    for e in range(X)
                ]
            if mode == "projected":
                matrix = [
                    [
                        h.F((32 - e) / 16) if k in (0, 1024, 2879) else 0.0
                        for k in range(D)
                    ]
                    for e in range(X)
                ]
            for row in range(C):
                if mode == "fixed":
                    z = (
                        [0.0] * X
                        if pattern == 0
                        else (
                            [h.F(-3.4028234663852886e38)] * X
                            if pattern == 3
                            else (
                                [h.F(-3.2e38)] * X
                                if pattern == 4
                                else [h.F(((e + row) % X) / 16) for e in range(X)]
                            )
                        )
                    )
                    if pattern == 2:
                        z = [h.F(3.2e38) if e == 31 else h.F(-3.2e38) for e in range(X)]
                    inputs += z if 0 <= row < A <= C else [float("nan")] * X
                else:
                    if actual:
                        chosen = ((0, 1.0), (5, 0.75), (13, 0.5), (31, 0.25))
                        x = [
                            h.F(
                                math.fsum(
                                    coefficient * matrix[e][k]
                                    for e, coefficient in chosen
                                )
                                / 64
                                * (1 + row % 3 / 8)
                            )
                            for k in range(D)
                        ]
                    elif corrected:
                        x = [1.0] + [0.0] * (D - 1)
                    else:
                        x = [0.0] * D
                        x[(0, 1024, 2879)[row % 3]] = h.F(1 + row % 3 / 8)
                    z = [
                        h.F(math.fsum(w * v for w, v in zip(wrow, x)))
                        for wrow in matrix
                    ]
                    inputs += x if 0 <= row < A <= C else [float("nan")] * D
                if corrected:
                    exponentials = [math.exp(v - max(z)) for v in z]
                    total = math.fsum(exponentials)
                    scores = [
                        h.F(v / total + correction)
                        for v, correction in zip(exponentials, b)
                    ]
                else:
                    scores = [h.F(v + correction) for v, correction in zip(z, b)]
                ordered = sorted(range(X), key=lambda e: (-scores[e], e))
                selected = ordered[:T]
                if actual:
                    gamma = 128 * 2**-24 / (1 - 128 * 2**-24)
                    errors = [
                        gamma * math.fsum(abs(w * v) for w, v in zip(wrow, x))
                        + 2**-23 * abs(score)
                        for wrow, score in zip(matrix, scores)
                    ]
                    margins = [
                        scores[ordered[i]]
                        - scores[ordered[i + 1]]
                        - errors[ordered[i]]
                        - errors[ordered[i + 1]]
                        for i in range(T)
                    ]
                    assert min(margins) > 0, (layer, row, margins)
                    receipt["margins"].append(min(margins))
                weight_logits = z if corrected else scores
                maximum = max(weight_logits[e] for e in selected)
                numerator = [
                    math.exp(float(weight_logits[e]) - maximum) for e in selected
                ]
                expected = [h.F(v / math.fsum(numerator)) for v in numerator]
                active = 0 <= row < A <= C
                ids += selected if active else [0] * T
                weights += expected if active else [0.0] * T
            init = {"input": packed(inputs), "bias": packed(b)}
            if mode != "fixed":
                init["router"] = (
                    blobs[0] if actual else packed([v for w in matrix for v in w])
                )
            for key, data in init.items():
                raw.blob_initializer(out, name + ".init_" + key, [(0, data)])
            for key, data in (("ids", packed(ids, "i")), ("weights", packed(weights))):
                raw.blob_initializer(out, name + ".expected_" + key, [(0, data)])
            out.func(name + ".init", args)
            h.count_init(out, A)
            for key in init:
                out.add(f"  func.call @{name}.init_{key}(%{key}) : (buffer)")
            out.end()
            out.func(name + ".expected", args)
            for key in ("ids", "weights"):
                out.add(f"  func.call @{name}.expected_{key}(%{key}) : (buffer)")
            out.end()
            body = f"  %C=index.constant {C}:index\n"
            if mode == "fixed":
                body += "  kernel.launch @routed.fixed_softmax4[%C](%C,%input,%router,%count,%bias,%ids,%weights):[index](index,buffer,buffer,buffer,buffer,buffer,buffer)"
            elif corrected:
                body += f"""  %D=index.constant {D}:index
  %X=index.constant {X}:index
  %T=index.constant {T}:index
  kernel.launch @llm.routing.softmax_bias_topk[%C,%X,%D,%T](%C,%X,%D,%T,%input,%router,%bias,%count,%ids,%weights):[index,index,index,index](index,index,index,index,buffer,buffer,buffer,buffer,buffer,buffer)"""
            else:
                body += f"""  %D=index.constant {D}:index
  %X=index.constant {X}:index
  %T=index.constant {T}:index
  %origin=index.constant 0:offset
  %cv=buffer.view %count[%origin]:buffer -> view<3xi32>
  %xv=buffer.view %input[%origin]:buffer -> view<[%C]x[%D]xf32>
  %rv=buffer.view %router[%origin]:buffer -> view<[%X]x[%D]xf32>
  %bv=buffer.view %bias[%origin]:buffer -> view<[%X]xf32>
  %iv=buffer.view %ids[%origin]:buffer -> view<[%C]x[%T]xi32>
  %wv=buffer.view %weights[%origin]:buffer -> view<[%C]x[%T]xf32>
  template.apply<@llm.routing.softmax_bias_top4>(%C,%D,%X,%T,%cv,%xv,%rv,%bv,%iv,%wv):(index,index,index,index,view<3xi32>,view<[%C]x[%D]xf32>,view<[%X]x[%D]xf32>,view<[%X]xf32>,view<[%C]x[%T]xi32>,view<[%C]x[%T]xf32>)"""
            out.command(name + ".actual", args, body)
            tensors = [
                ("count", 3, "i32", 0),
                ("input", C * (X if mode == "fixed" else D), "f32", 0.0),
                ("router", X * D if mode != "fixed" else 1, "f32", 0.0),
                ("bias", X, "f32", 0.0),
                ("ids", C * T, "i32", 99),
                ("weights", C * T, "f32", 99.0),
            ]
            out.scenario(
                name,
                tensors,
                args,
                approx={"weights": (2e-5, 1e-4)},
                repeat=3 if C == 17 else 1,
            )
            if mode == "fixed" and A == C and pattern == 1:
                h.benchmark_aliases(out, name, f"softmax4_from_logits_c{C}")
    Path(destination).write_text("".join(out.lines))
    Path(str(destination) + ".receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


def main():
    helpers, real, destination, mode, C, *extra = sys.argv[1:]
    h, raw = load(helpers, "softmax_base"), load(real, "softmax_raw")
    emit(
        h,
        raw,
        destination,
        mode,
        int(C),
        json.loads(Path(extra[0]).read_text()) if extra else None,
        int(extra[1]) if extra else 0,
    )


if __name__ == "__main__":
    main()
