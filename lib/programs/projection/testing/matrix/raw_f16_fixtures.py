#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent raw F16 wire/rounding oracles and same-provider subjects.

Only fixture serialization/guard macros are reused. Policy, weights and products
below do not call a production codec or copy the provider's tiled schedule.
Coarse dyadic anchors are bitwise; rounding-rich operands use the existing
fixture tolerance with bitwise inactive rows/guards. Mathematical and ordered
typed F32 oracles agree independently; WMMA is not claimed bitwise for that set.
"""

import functools
import math
from pathlib import Path
import struct
import sys

from preparation_subjects_fixtures import scenario
from canonical_fixtures import fixture_config


def rounded(value, kind):
    return struct.unpack("<" + kind, struct.pack("<" + kind, value))[0]


def factors(values):
    maximum = max(map(abs, values))
    exponent = min(100, max(0, math.floor(math.log2(maximum)) - 13)) if maximum else 0
    return 2.0**-exponent, 2.0**exponent


def input_value(row, k, rounding=True):
    # Halfway and below-halfway residuals exercise the activation cast, while
    # large rows exercise power-of-two scale and inverse restoration.
    multiplier = 2.0**20 if row % 3 == 2 else 1.0
    return rounded(
        (
            ((k % 11 - 5) / 8 + (1 / 4096 if k % 4 == 0 else 0))
            if rounding
            else (row % 3 + 1) / 8
        )
        * multiplier,
        "f",
    )


def weight_value(column, k, exact=False):
    if exact:
        return (k // 64 + 1) * (column % 3 + 1) / 16
    return rounded((k % 7 - 3) * (column % 3 + 1) / 16, "e")


@functools.lru_cache(maxsize=None)
def product(row, column, width, prepared, rounding=True):
    original = [input_value(row, k, rounding) for k in range(width)]
    scale, inverse = factors(original)
    values = [rounded(rounded(x * scale, "f"), "e") for x in original]
    weights = [weight_value(column, k, not rounding) for k in range(width)]
    # F16 products here are exact in F64 and F32; compare independent high
    # precision math with explicit ordered F32 accumulation before restoration.
    exact = rounded(math.fsum(x * w for x, w in zip(values, weights)), "f")
    ordered = 0.0
    for x, w in zip(values, weights):
        ordered = rounded(ordered + rounded(x * w, "f"), "f")
    assert exact == ordered, (row, column, width)
    return rounded(ordered * inverse, "f")


def pack(values, kind):
    return b"".join(struct.pack("<" + kind, value) for value in values)


DECL = """
template.decl @ggml.qk.f16_fma16(%tag:index,%weight:buffer,%origin:offset,%column:index) -> (vector<16xf16>)
template.decl @ggml.qk.f16_block_bytes(%tag:index) -> (offset)
template.decl @llm.projection.raw_f16_prepared(%tag:index,%rows:index,%width:index,%columns:index,%bytes:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%scales:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.raw_f16_matrix(%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.policy_rows(%policy:index,%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""


def fixture(
    capacity,
    active,
    width=256,
    columns=64,
    prepared=False,
    depth=1,
    factor=4,
    baseline=False,
    exact=False,
):
    rows = capacity if baseline or prepared else ((capacity + 63) // 64) * 64
    live = active if 0 <= active <= capacity else 0
    rounding = not exact
    cut = "baseline" if baseline else "prepared" if prepared else "complete"
    if exact:
        cut += "_exact"
    name = f"raw_f16_{cut}_c{capacity}_a{active}_k{width}_n{columns}_d{depth}_f{factor}".replace(
        "-", "m"
    )
    inputs = {"count": pack([active, 123, -456], "i")}
    x, scales = [], []
    for row in range(capacity):
        original = [input_value(row, k, rounding) for k in range(width)]
        scale, inverse = factors(original)
        if prepared and row >= live:
            original = [0.0] * width
            scale, inverse = 0.0, 0.0
        x.extend([rounded(v * scale, "e") for v in original] if prepared else original)
        scales.extend([scale, inverse])
    inputs["input"] = pack(x, "e" if prepared else "f")
    inputs["weight"] = pack(
        [weight_value(c, k, exact) for c in range(columns) for k in range(width)], "e"
    )
    buffers = [
        ("input", "f16" if prepared else "f32", capacity * width, -777.0),
        ("weight", "i8", width * columns * 2, -55),
        ("count", "i32", 3, -99),
        ("product", "f32", rows * columns, -888.0),
    ]
    if prepared:
        inputs["scales"] = pack(scales, "f")
        buffers.append(("scales", "f32", capacity * 2, -999.0))
    expected = []
    for r in range(rows):
        for c in range(columns):
            if r >= live:
                value = 0.0
            elif baseline:
                value = 0.0
                for k in range(width):
                    value = rounded(
                        value + rounded(input_value(r, k) * weight_value(c, k), "f"),
                        "f",
                    )
            else:
                value = product(r, c, width, prepared, rounding)
            expected.append(value)
    command = f"""  %C = index.constant {capacity} : index
  %R = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %B = index.constant {width * columns * 2} : index
  %tag = index.constant 1 : index
  %depth = index.constant {depth} : index
  %factor = index.constant {factor} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
"""
    if baseline:
        command += "  template.apply<@llm.projection.policy_rows>(%tag,%C,%K,%N,%tag,%B,%count,%input,%w,%product) : (index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
    elif prepared:
        command += "  template.apply<@llm.projection.raw_f16_prepared>(%tag,%R,%K,%N,%B,%depth,%factor,%count,%input,%scales,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,buffer)\n"
    else:
        command += "  template.apply<@llm.projection.raw_f16_matrix>(%C,%K,%N,%tag,%B,%depth,%factor,%count,%input,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
    return scenario(
        name,
        buffers,
        inputs,
        {"product": pack(expected, "f")},
        command,
        benchmark=active == capacity
        or (prepared and capacity == 64 and active == 17 and not exact),
        approximate=() if baseline or exact else ("product",),
        inactive=(rows - live) * columns if not baseline and not exact else 0,
    )


def codec_fixture():
    bits = (
        0x0000,
        0x8000,
        0x0001,
        0x8001,
        0x03FF,
        0x0400,
        0x3555,
        0xB555,
        0x3C00,
        0xBC00,
        0x3C01,
        0x3BFF,
        0x7BFF,
        0xFBFF,
        0x4000,
        0xC000,
    )
    wire = struct.pack("<16H", *bits)
    code = """
kernel.def @raw_f16_codec_probe() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%weight:buffer,%product:buffer,%stride:buffer) {
  %tag = index.constant 1 : index
  %row_origin = index.constant 32 : offset
  %column = index.constant 16 : index
  %origin = index.constant 0 : offset
  %values = template.apply<@ggml.qk.f16_fma16>(%tag,%weight,%row_origin,%column) : (index,buffer,offset,index) -> (vector<16xf16>)
  %bytes = vector.bitcast %values : vector<16xf16> to vector<32xi8>
  %out = buffer.view %product[%origin] : buffer -> view<32xi8>
  vector.store %bytes,%out[0] : vector<32xi8>,view<32xi8>
  %stride_view = buffer.view %stride[%origin] : buffer -> view<1xi32>
  %row_bytes = template.apply<@ggml.qk.f16_block_bytes>(%tag) : (index) -> (offset)
  %size = index.cast %row_bytes : offset to i32
  view.store %size,%stride_view[0] : i32,view<1xi32>
  kernel.return
}
"""
    return code + scenario(
        "raw_f16_codec_identity",
        [
            ("weight", "i8", 128, -55),
            ("product", "i8", 32, -33),
            ("stride", "i32", 1, -99),
        ],
        {"weight": b"\x77" * 64 + wire + b"\x66" * 32},
        {"product": wire, "stride": pack([512], "i")},
        "  kernel.launch @raw_f16_codec_probe[](%weight,%product,%stride) : [](buffer,buffer,buffer)\n",
    )


def emit():
    text = DECL + fixture_config(tokens=512) + codec_fixture()
    text += fixture(64, 17, prepared=True, exact=True)
    text += fixture(17, 17, exact=True)
    for active in (0, 1, 17, 63, 64):
        text += fixture(64, active, prepared=True)
    text += fixture(64, 17, width=512, columns=128, prepared=True, depth=2, factor=1)
    for capacity in (17, 128):
        for active in (0, 1, capacity - 1, capacity):
            text += fixture(capacity, active)
    text += fixture(17, 17, width=512, depth=2, factor=1)
    text += fixture(64, 17, prepared=True, depth=2, factor=1)
    text += fixture(128, 128, prepared=True)
    text += fixture(128, 128, prepared=True, depth=2, factor=1)
    text += fixture(17, 17, baseline=True)
    text += fixture(128, 128, baseline=True)
    for capacity in (1, 16):
        for active in sorted({-1, 0, 1, capacity, capacity + 1}):
            text += fixture(capacity, active, baseline=True)
    # A concrete policy difference must stay observable on the host too.
    original = sum(input_value(0, k) * weight_value(0, k) for k in range(256))
    assert product(0, 0, 256, False) != rounded(original, "f")
    return text


def negatives():
    text = DECL + fixture_config(tokens=512)
    for name, capacity, width, columns, tag, size, depth, factor in (
        ("capacity1", 1, 256, 64, 1, 32768, 1, 4),
        ("capacity16", 16, 256, 64, 1, 32768, 1, 4),
        ("tag", 17, 256, 64, 30, 32768, 1, 4),
        ("width", 17, 128, 64, 1, 16384, 1, 4),
        ("columns", 17, 256, 63, 1, 32256, 1, 4),
        ("bytes", 17, 256, 64, 1, 32766, 1, 4),
        ("depth", 17, 256, 64, 1, 32768, 0, 4),
        ("factor", 17, 256, 64, 1, 32768, 1, 0),
    ):
        command = f"""  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %tag = index.constant {tag} : index
  %B = index.constant {size} : index
  %depth = index.constant {depth} : index
  %factor = index.constant {factor} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.raw_f16_matrix>(%C,%K,%N,%tag,%B,%depth,%factor,%count,%input,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
"""
        text += scenario(
            "reject_raw_f16_" + name,
            [
                ("input", "f32", capacity * width, 0.0),
                ("weight", "i8", size, 0),
                ("count", "i32", 3, 0),
                ("product", "f32", 64 * columns, -888.0),
            ],
            {},
            {},
            command,
        )
    return text


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(negatives() if len(sys.argv) > 2 else emit())
