#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Current dense Q8 regimes and F16 counterparts, with independent wire oracles.

These subjects exercise maintained public providers. C1/4/8/16 are actual launch
capacities, not invented r1/t4/t8/t16 specializations. Ordinary, packed gate/up,
and public matrix callers keep their different selection/rounding contracts.
"""

import math
from pathlib import Path
import struct
import sys

import preparation_subjects_fixtures as prep

HEADER = prep.HEADER + """
template.decl @llm.ffn.swiglu_packed(%policy:index,%rows:index,%capacity:index,%width:index,%columns:index,%gt:index,%ut:index,%gb:index,%ub:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%packed:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)
template.decl @llm.projection.scaled_f16_swiglu(%rows:index,%width:index,%columns:index,%gb:index,%ub:index,%count:buffer,%input:buffer,%scales:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)
template.decl @llm.projection.matrix(%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.gated_matrix(%rows:index,%width:index,%columns:index,%gt:index,%ut:index,%gb:index,%ub:index,%count:buffer,%input:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)
template.decl @llm.projection.policy_rows(%profile:index,%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def input_row(row, width):
    values, codes = prep.q8_row(row, width)
    # Below a Q8 rounding boundary, but visible to half narrowing and MMQ sum.
    step = (-1 if row % 2 else 1) * 2.0 ** (row % 3) / 32768
    for k in range(width):
        if (k // 32) % 4 == 1 and k % 4 == 1:
            values[k] += step
    return values, codes


def weights(tag, width, columns, role=0):
    wire, logical = bytearray(), []
    for column in range(columns):
        sign = -1 if (column + role) % 2 else 1
        d = (column % 4 + role + 1) / 4096
        code = 1 + (column + role) % 7
        if tag == 12:
            d *= sign
            minimum = d * (role + 1) / 2
            if column == 0 and role == 0:
                # Exact zero logical Q4 weights isolate MMQ's original sum
                # correction from canonical/F16, beyond the existing budget.
                d = minimum = 1 / 16
            block = (
                struct.pack("<ee", d, minimum)
                + bytes([1] * 8 + [17] * 4)
                + bytes([code * 17] * 128)
            )
            coefficient = d * code
        else:
            assert tag == 14
            unsigned = code + 32
            block = (
                bytes([(unsigned & 15) * 17] * 128)
                + bytes([(unsigned >> 4) * 85] * 64)
                + bytes([sign & 255] * 16)
                + struct.pack("<e", d)
            )
            coefficient, minimum = sign * d * code, 0.0
        wire.extend(block * (width // 256))
        # Both staged half coefficients are exact for these chosen dyadics.
        assert half(coefficient - minimum) == coefficient - minimum
        logical.append((coefficient, minimum))
    return bytes(wire), logical


def q8_dot(values, codes, coefficient, minimum, mmq):
    total = 0.0
    for begin in range(0, len(values), 32):
        v, q = values[begin : begin + 32], codes[begin : begin + 32]
        # Recover a known exact dyadic extremum scale, not native reciprocal bits.
        scale = max(map(abs, v)) / 127
        assert scale == 0 or math.frexp(scale)[0] == 0.5
        s = half(math.fsum(v) if mmq else sum(q) * scale)
        total += coefficient * sum(q) * half(scale) - minimum * s
    return prep.f32(total)


def silu_product(gate, up):
    return prep.f32(prep.f32(gate / (1 + math.exp(-gate))) * up)


def case(
    policy,
    capacity,
    active,
    tags,
    width=256,
    columns=256,
    cut="complete",
    caller="explicit",
):
    gated = len(tags) == 2
    kind = "gate" if gated else "ordinary"
    name = f"dense_{kind}_p{policy}_q{'_'.join(map(str,tags))}_c{capacity}_a{active}_k{width}_n{columns}_{cut}_{caller}"
    padded = (capacity + 63) // 64 * 64 if policy == 2 else capacity
    public = caller != "explicit"
    buffers = [("input", "f32", capacity * width, -777.0), ("count", "i32", 3, -19)]
    inputs = {"count": prep.bytes_of([active, 7, 11], "i")}
    outputs = {}
    source, defined, packet = [], [], bytearray()
    halves = []
    for row in range(capacity):
        values, codes = input_row(row, width)
        live = row < active
        source.extend(values if live else [math.nan] * width)
        defined.extend(values if live else [0.0] * width)
        if policy == 0 and not live:
            packet.extend(bytes([91]) * (width // 128 * 144))
        else:
            packet.extend(
                prep.packet_bytes(
                    values if live else [0.0] * width,
                    codes if live else [0] * width,
                    policy == 0 and active > 8,
                )
            )
        halves.extend([half(x) for x in values] if live else [0.0] * width)
    halves += [0.0] * ((padded - capacity) * width)
    factors = [
        v for row in range(padded) for v in ((1.0, 1.0) if row < active else (0.0, 0.0))
    ]
    inputs["input"] = prep.bytes_of(source, "f")
    command = f"""  %C = index.constant {capacity} : index
  %P = index.constant {padded} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %policy = index.constant {min(policy,1)} : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %fixed = scalar.constant -1 : i32
"""
    logical = []
    for role, tag in zip(("weight", "up"), tags):
        wire, coefficients = weights(tag, width, columns, int(role == "up"))
        buffers.append((role, "i8", len(wire), 19))
        inputs[role] = wire
        logical.append(coefficients)
        command += f"  %{role}_tag = index.constant {tag} : index\n  %{role}_bytes = index.constant {len(wire)} : index\n  %{role}_view = buffer.view %{role}[%origin] : buffer -> view<[%{role}_bytes]xi8>\n"
    if not public:
        if policy == 2:
            buffers += [
                ("prepared", "f16", padded * width, -991.0),
                ("scales", "f32", padded * 2, -991.0),
            ]
            target = inputs if cut == "prepared" else outputs
            target["prepared"] = prep.bytes_of(halves, "e")
            target["scales"] = prep.bytes_of(factors, "f")
            if cut == "complete":
                command += "  kernel.launch @llm.projection.prepare_scaled_f16[%C,%P,%K](%C,%P,%K,%origin,%count,%input,%scales,%prepared) : [index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)\n"
        else:
            buffers.append(("packed", "i8", len(packet), 91))
            (inputs if cut == "prepared" else outputs)["packed"] = bytes(packet)
            if cut == "complete":
                original = "%input"
                if policy == 1:
                    buffers.append(("prefix", "f32", capacity * width, -991.0))
                    outputs["prefix"] = prep.bytes_of(defined, "f")
                    command += "  kernel.launch @llm.projection.prepare_f32_prefix[%C,%K](%C,%K,%count,%input,%prefix) : [index,index](index,index,buffer,buffer,buffer)\n"
                    original = "%prefix"
                command += f"  template.apply<@llm.projection.pack_input>(%policy,%C,%C,%K,%zero,%fixed,%origin,%count,{original},%packed) : (index,index,index,index,index,i32,offset,buffer,buffer,buffer)\n"
    buffers.append(("product", "f32", padded * columns, -991.0))
    products = []
    for row in range(padded):
        if row >= active:
            untouched = (policy == 0) or (
                gated
                and caller == "matrix"
                and (policy == 1 or (tags != (12, 12) and row >= capacity))
            )
            products.extend([-991.0 if untouched else 0.0] * columns)
            continue
        values, codes = input_row(row, width)
        for column in range(columns):
            dots = []
            for weight in logical:
                coefficient, minimum = weight[column]
                dot = (
                    prep.f32(
                        math.fsum(half(x) * (coefficient - minimum) for x in values)
                    )
                    if policy == 2
                    else q8_dot(
                        values, codes, coefficient, minimum, policy == 0 and active > 8
                    )
                )
                dots.append(dot)
            products.append(silu_product(*dots) if gated else dots[0])
    outputs["product"] = prep.bytes_of(products, "f")
    if public:
        if gated:
            command += "  template.apply<@llm.projection.gated_matrix>(%C,%K,%N,%weight_tag,%up_tag,%weight_bytes,%up_bytes,%count,%input,%weight_view,%up_view,%product) : (index,index,index,index,index,index,index,buffer,buffer,view<[%weight_bytes]xi8>,view<[%up_bytes]xi8>,buffer)\n"
        elif caller == "matrix":
            command += "  template.apply<@llm.projection.matrix>(%C,%K,%N,%weight_tag,%weight_bytes,%count,%input,%weight_view,%product) : (index,index,index,index,index,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
        else:
            command += "  template.apply<@llm.projection.policy_rows>(%zero,%C,%K,%N,%weight_tag,%weight_bytes,%count,%input,%weight_view,%product) : (index,index,index,index,index,index,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
    elif gated:
        if policy == 2:
            command += "  template.apply<@llm.projection.scaled_f16_swiglu>(%P,%K,%N,%weight_bytes,%up_bytes,%count,%prepared,%scales,%weight_view,%up_view,%product) : (index,index,index,index,index,buffer,buffer,buffer,view<[%weight_bytes]xi8>,view<[%up_bytes]xi8>,buffer)\n"
        else:
            command += "  template.apply<@llm.ffn.swiglu_packed>(%policy,%C,%C,%K,%N,%weight_tag,%up_tag,%weight_bytes,%up_bytes,%zero,%fixed,%origin,%count,%packed,%weight_view,%up_view,%product) : (index,index,index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%weight_bytes]xi8>,view<[%up_bytes]xi8>,buffer)\n"
    elif policy == 2:
        command += "  template.apply<@llm.projection.scaled_f16_store>(%weight_tag,%P,%K,%N,%weight_bytes,%count,%prepared,%scales,%weight_view,%product) : (index,index,index,index,index,buffer,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
    else:
        command += "  template.apply<@llm.projection.project_packed>(%policy,%weight_tag,%C,%C,%K,%N,%weight_bytes,%zero,%fixed,%origin,%count,%packed,%weight_view,%product) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
    return prep.scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        benchmark=True,
        approximate=("product",),
        inactive=(padded - active) * columns,
        inactive_numeric_zero=(policy == 1 and 14 in tags),
    )


def catalog():
    cases = []

    def add(policy, c, a, tags, **kw):
        cases.append(dict(policy=policy, capacity=c, active=a, tags=tags, **kw))

    for p in (0, 1):
        for tag in (12, 14):
            for c, counts in (
                (1, (0, 1)),
                (4, (0, 1, 3, 4)),
                (8, (1, 7, 8)),
                (16, (1, 9, 15, 16)),
            ):
                for a in counts:
                    add(p, c, a, (tag,))
            add(p, 4, 3, (tag,), columns=13)
            add(p, 1, 1, (tag,), width=768)
            if p == 1:
                add(p, 1, 1, (tag,), width=2048)
    for tags in ((12, 12), (12, 14), (14, 12), (14, 14)):
        for c, a in ((1, 1), (4, 1), (4, 3), (4, 4)):
            add(1, c, a, tags)
        add(2, 17, 17, tags, caller="matrix" if tags != (12, 12) else "explicit")
    add(1, 16, 9, (12, 12))
    add(1, 1, 1, (12, 12), width=1280)
    for tag in (12, 14):
        for a in (1, 16, 17):
            add(2, 17, a, (tag,))
        for c in (1, 4, 16, 17):
            add(2 if c == 17 else 1, c, 1, (tag,), caller="matrix")
            add(0, c, 1, (tag,), caller="policy")
    # The actual public gated_matrix small-row path stays separate, including C1.
    add(1, 1, 1, (12, 12), caller="matrix")
    add(1, 4, 3, (12, 12), caller="matrix")
    for p, c, a, tags in (
        (0, 1, 1, (12,)),
        (0, 16, 9, (14,)),
        (1, 1, 1, (12, 12)),
        (2, 17, 17, (12,)),
        (2, 17, 17, (12, 12)),
    ):
        add(p, c, a, tags, cut="prepared")
    assert len(cases) == len(
        {tuple(sorted((k, str(v)) for k, v in row.items())) for row in cases}
    )
    return cases


def emit():
    return (
        HEADER
        + prep.fixture_config(tokens=512, groups=4096)
        + "".join(case(**row) for row in catalog())
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
