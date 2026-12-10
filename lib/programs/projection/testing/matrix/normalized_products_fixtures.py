#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent products for normalized SwiGLU callers, plus retained controls."""

import math
from pathlib import Path
import struct
import sys

import fixtures
import canonical_fixtures as h
import codec_tile_fixtures as codecs
import preparation_subjects_fixtures as checks
from goldens import prepare, silu

HEADER = """template.decl @llm.ffn.matrix_swiglu_products(%C:index,%D:index,%F:index,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%output:buffer)
template.decl @llm.ffn.canonical_swiglu(%C:index,%D:index,%F:index,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%output:buffer)
kernel.decl @llm.ffn.define_fallback_rows(%C:index,%F:index) launch(%logical:index,%width:index,%output:buffer)
"""


def emit(C, active, tags, ordinal):
    D = F = 256
    P = 64 if C > 16 else C
    inputs = [h.input_row(r, D) for r in range(C)]
    buffers = [("count", "i32", 3, -7), ("input", "f32", C * D, -777.0)]
    common = {"count": struct.pack("<iii", active, 73, -91)}
    observed = (
        inputs
        if C == 1
        else [
            row if r < max(0, min(C, active)) else [math.nan] * D
            for r, row in enumerate(inputs)
        ]
    )
    common["input"] = struct.pack(
        "<" + "f" * (C * D), *(x for row in observed for x in row)
    )
    weights, logical = {}, {}
    for role, tag in zip(("gate", "up", "down"), tags):
        wire, values = codecs.weights(tag, D, F)
        # Up is a distinct role, never an alias of gate's pattern.
        if role == "up":
            stride = len(wire) // F
            wire = wire[5 * stride :] + wire[: 5 * stride]
            values = values[5:] + values[:5]
        weights[role], logical[role] = bytes(wire), values
        common[role] = bytes(wire)
        buffers.append((role, "i8", len(wire), -23))
    buffers.append(("product", "f32", P * D, -991.0))
    command = f" %C=index.constant {C}:index\n %D=index.constant {D}:index\n %F=index.constant {F}:index\n %origin=index.constant 0:offset\n"
    for role, tag in zip(("gate", "up", "down"), tags):
        command += f" %{role}T=index.constant {tag}:index\n %{role}B=index.constant {len(weights[role])}:index\n %{role}W=buffer.view %{role}[%origin]:buffer->view<[%{role}B]xi8>\n"
    call = "(%C,%D,%F,%gateT,%upT,%downT,%gateB,%upB,%downB,%count,%input,%gateW,%upW,%downW,%product):(index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%gateB]xi8>,view<[%upB]xi8>,view<[%downB]xi8>,buffer)\n"
    actual = command + " template.apply<@llm.ffn.matrix_swiglu_products>" + call
    expected = {}
    valid = 0 <= active <= C
    if C > 16 and valid:
        output = []
        for values in inputs[:active]:
            prepared, _, inverse = prepare(values)
            products = {
                role: [
                    h.f32(
                        h.f32(
                            math.fsum(x * h.f16(w) for x, w in zip(prepared, channel))
                        )
                        * inverse
                    )
                    for channel in logical[role]
                ]
                for role in ("gate", "up")
            }
            activated = [
                h.f32(h.f32(silu(g)) * u)
                for g, u in zip(products["gate"], products["up"])
            ]
            prepared, _, inverse = prepare(activated)
            output.extend(
                h.f32(
                    h.f32(math.fsum(x * h.f16(w) for x, w in zip(prepared, channel)))
                    * inverse
                )
                for channel in logical["down"]
            )
        output.extend([0.0] * ((P - active) * D))
        expected["product"] = struct.pack("<" + "f" * len(output), *output)
    name = f"normalized_products_{ordinal}"
    unchecked = ()
    if C == 1:
        # Native references are semantic functions. Run the retained control on
        # the device too and reuse the existing exact byte-equality witness.
        buffers += [("control", "f32", P * D, -991.0), ("flags", "i32", 256, -71)]
        actual += " template.apply<@llm.ffn.canonical_swiglu>" + call.replace(
            "%product)", "%control)"
        )
        actual += f" %bytes=index.constant {P*D*4}:index\n kernel.launch @normalized_products.equal[%bytes](%bytes,%product,%control,%flags):[index](index,buffer,buffer,buffer)\n"
        expected = {"flags": struct.pack("<256i", *([1] * 256))}
        unchecked = ("product", "control")
    text = checks.scenario(
        name,
        buffers,
        common,
        expected,
        actual,
        approximate=("product",) if C > 16 and expected else (),
        inactive=(P - active) * D if C > 16 and expected else 0,
        inactive_numeric_zero=True,
        unchecked=unchecked,
    )
    return text


def main():
    source = (
        h.fixture_config(tokens=64)
        + HEADER
        + checks.bitwise_equal_kernel("normalized_products.equal")
    )
    ordinal = 0
    for tags in ((13, 8, 6), (12, 14, 13), (8, 8, 8)):
        for active in (0, 2, 17, 18, 64, -1):
            source += emit(17, active, tags, ordinal)
            ordinal += 1
    for active in (0, 1, 2, -1):
        source += emit(1, active, (13, 8, 6), ordinal)
        ordinal += 1
    # The fallback-prefix initializer is separately observed over logical C,
    # including its P-C tail and exact canaries; no partial-model gain claim.
    values = [0.0] * (17 * 256) + [-991.0] * ((64 - 17) * 256)
    source += checks.scenario(
        "normalized_private_prefix",
        [("product", "f32", 64 * 256, -991.0)],
        {},
        {"product": struct.pack("<" + "f" * len(values), *values)},
        " %C=index.constant 17:index\n %F=index.constant 256:index\n kernel.launch @llm.ffn.define_fallback_rows[%C,%F](%C,%F,%product):[index,index](index,index,buffer)\n",
    )
    Path(sys.argv[1]).write_text(source.replace("->", " -> "))


if __name__ == "__main__":
    main()
