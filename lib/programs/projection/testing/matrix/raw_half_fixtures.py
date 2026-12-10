#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent raw-storage wire, IEEE-cast and complete-product subjects.

Only serialization/check scaffolding is shared. Scalar wire decoding and typed
arithmetic are independent of production codecs and of the tiled MMA schedule.
"""

import functools
import math
from pathlib import Path
import struct
import sys

from canonical_fixtures import bank, fixture_config
from preparation_subjects_fixtures import scenario


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def half(x):
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def decode(tag, wire):
    if tag == 30:
        return struct.unpack(
            "<f", struct.pack("<I", struct.unpack("<H", wire)[0] << 16)
        )[0]
    return struct.unpack("<" + ("f" if tag == 0 else "e"), wire)[0]


def weight_wire(tag, channel, k, overflow=False, underflow=False):
    if underflow:
        return struct.pack("<H", 0x3300) if tag == 30 else struct.pack("<f", 2.0**-25)
    if overflow:
        return struct.pack("<H", 0x4780) if tag == 30 else struct.pack("<f", 65536.0)
    if tag == 30:
        words = (0x3E01, 0xBE81, 0x3F41, 0xBC03, 0x3D85, 0x3F02, 0xBEC1)
        return struct.pack("<H", words[(k + channel * 3) % len(words)])
    x = ((k % 13 - 6) * (channel % 3 + 1) / 32) + (1 / 2048 if k % 5 == 0 else 3 / 2048)
    return struct.pack("<" + ("f" if tag == 0 else "e"), x)


def x_value(row, k, overflow=False, underflow=False):
    if underflow:
        return 65536.0
    if overflow:
        return 1.0
    return f32(
        ((k % 7 - 3) / 8 + (1 / 4096 if k % 3 == 0 else 0))
        * (2.0**18 if row % 3 == 2 else row % 3 + 1)
    )


def preparation(row, width, overflow=False, underflow=False):
    values = [x_value(row, k, overflow, underflow) for k in range(width)]
    maximum = max(map(abs, values))
    exponent = max(0, min(100, math.floor(math.log2(maximum)) - 13)) if maximum else 0
    scale, inverse = 2.0**-exponent, 2.0**exponent
    return [half(f32(x * scale)) for x in values], scale, inverse


@functools.lru_cache(maxsize=None)
def oracle(tag, row, channel, width, baseline=False):
    x, _, inverse = preparation(row, width)
    w = [decode(tag, weight_wire(tag, channel, k)) for k in range(width)]
    if baseline:
        x, inverse = [x_value(row, k) for k in range(width)], 1.0
    else:
        w = [half(v) for v in w]
    total = 0.0
    for a, b in zip(x, w):
        total = f32(total + f32(a * b))
    typed = f32(total * inverse)
    mathematical = f32(math.fsum(a * b for a, b in zip(x, w)) * inverse)
    assert math.isfinite(typed) and math.isfinite(mathematical)
    assert abs(typed - mathematical) <= 0.0001 + 0.0005 * abs(mathematical)
    return typed


def pack(values, kind):
    return b"".join(struct.pack("<" + kind, x) for x in values)


DECL = """
kernel.decl @llm.platform.raw_scaled_f16_store(%tag:index,%rows:index,%width:index,%columns:index,%depth:index,%factor:index) launch(%tag:index,%rows:index,%width:index,%columns:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.platform.raw_f16_scaled_store(%rows:index,%width:index,%columns:index,%depth:index,%factor:index) launch(%rows:index,%width:index,%columns:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)
template.decl @ggml.qk.f16_fma16(%tag:index,%weight:buffer,%origin:offset,%column:index) -> (vector<16xf16>)
template.decl @ggml.qk.f16_block_bytes(%tag:index) -> (offset)
template.decl @llm.projection.raw_scaled_f16_prepared(%tag:index,%rows:index,%width:index,%columns:index,%bytes:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%scales:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.raw_scaled_f16_matrix(%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.policy_rows(%policy:index,%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""


def weight_initializer(name, tag, width, columns, overflow=False, underflow=False):
    """Copy independent logical wire seeds; no production decoder arithmetic."""
    row_bytes = width * (4 if tag == 0 else 2)
    seed = b"".join(
        weight_wire(tag, c, k, overflow, underflow)
        for c in range(3)
        for k in range(width)
    )
    data = bank(name + ".weight_seed", seed)
    code = f"""  %seed_origin = index.constant 0 : offset
  %seed_zero = index.constant 0 : index
  %seed_one = index.constant 1 : index
  %seed_three = index.constant 3 : index
  %seed_step = index.constant 16 : index
  %seed_columns = index.constant {columns} : index
  %seed_bytes = index.constant {row_bytes} : index
  %seed_buffer = global.load @{name}.weight_seed : buffer
  %seed = buffer.view %seed_buffer[%seed_origin] : buffer -> view<3x{row_bytes}xi8>
  %destination = buffer.view %weight[%seed_origin] : buffer -> view<{columns}x{row_bytes}xi8>
  scf.for %c = [%seed_zero to %seed_columns step %seed_one] {{
    %pattern = index.rem %c, %seed_three : index
    scf.for %byte = [%seed_zero to %seed_bytes step %seed_step] {{
      %wire = vector.load %seed[%pattern,%byte] : view<3x{row_bytes}xi8> -> vector<16xi8>
      vector.store %wire,%destination[%c,%byte] : vector<16xi8>,view<{columns}x{row_bytes}xi8>
    }}
  }}
"""
    return data, code


def fixture(
    tag,
    capacity,
    active,
    width=256,
    columns=64,
    prepared=False,
    baseline=False,
    depth=1,
    factor=4,
    overflow=False,
    underflow=False,
):
    rows = capacity if prepared or baseline else (capacity + 63) // 64 * 64
    live = active if 0 <= active <= capacity else 0
    cut = "baseline" if baseline else "prepared" if prepared else "complete"
    name = f"raw_half_t{tag}_{cut}_c{capacity}_a{active}_k{width}_n{columns}_d{depth}_f{factor}".replace(
        "-", "m"
    )
    if overflow or underflow:
        name += (
            ("_retained_overflow_range" if overflow else "_retained_underflow_range")
            if baseline
            else "_active_range_gap" if overflow else "_precision_gap"
        )
    size = width * columns * (4 if tag == 0 else 2)
    x, scales = [], []
    for r in range(capacity):
        hx, scale, inverse = preparation(r, width, overflow, underflow)
        if prepared:
            x += hx if r < live else [0.0] * width
            scales += [scale, inverse] if r < live else [0.0, 0.0]
        else:
            x += [x_value(r, k, overflow, underflow) for k in range(width)]
    buffers = [
        ("input", "f16" if prepared else "f32", capacity * width, -777.0),
        ("weight", "i8", size, -55),
        ("count", "i32", 3, -99),
        ("product", "f32", rows * columns, -888.0),
    ]
    inputs = {
        "input": pack(x, "e" if prepared else "f"),
        "count": pack([active, 123, -456], "i"),
    }
    if prepared:
        buffers.append(("scales", "f32", capacity * 2, -999.0))
        inputs["scales"] = pack(scales, "f")
    expected = [
        (
            (
                (width * (65536.0 if overflow else 65536.0 * 2.0**-25))
                if baseline
                else 0.0
            )
            if (overflow or underflow) and r < live
            else oracle(tag, r % 3, c % 3, width, baseline) if r < live else 0.0
        )
        for r in range(rows)
        for c in range(columns)
    ]
    outputs = {"product": pack(expected, "f")}
    command = f"""  %C = index.constant {capacity} : index
  %R = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %B = index.constant {size} : index
  %tag = index.constant {tag} : index
  %depth = index.constant {depth} : index
  %factor = index.constant {factor} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
"""
    if baseline:
        command += "  %policy = index.constant 1 : index\n  template.apply<@llm.projection.policy_rows>(%policy,%C,%K,%N,%tag,%B,%count,%input,%w,%product) : (index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
    elif prepared:
        command += "  template.apply<@llm.projection.raw_scaled_f16_prepared>(%tag,%R,%K,%N,%B,%depth,%factor,%count,%input,%scales,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,buffer)\n"
    else:
        command += "  template.apply<@llm.projection.raw_scaled_f16_matrix>(%C,%K,%N,%tag,%B,%depth,%factor,%count,%input,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
    if overflow and not baseline:
        buffers.append(("classification", "i32", columns, -999))
        outputs["classification"] = pack([int(active > 0)] * columns, "i")
        command += "  kernel.launch @raw_half_classify_and_clear[](%N,%product,%classification) : [](index,buffer,buffer)\n"
    text = scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        benchmark=(not overflow and not underflow and active == capacity)
        or (prepared and active == 17 and not overflow and not underflow),
        approximate=() if overflow or underflow or baseline else ("product",),
        inactive=(
            (rows - live) * columns
            if not overflow and not underflow and not baseline
            else 0
        ),
    )
    data, initialize = weight_initializer(
        name, tag, width, columns, overflow, underflow
    )
    start = text.index(f"func.def @{name}.init(")
    end = text.index("  func.return", start)
    return data + text[:end] + initialize + text[end:]


CLASSIFY = """
// Range diagnostic only: observe nonfinite active result, then clear only row0
// so whole-owner assertions still prove every inactive row/guard is positive0.
kernel.def @raw_half_classify_and_clear() {
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
} launch(%columns:index,%product:buffer,%classification:buffer) {
  %column = kernel.workitem.id<x> : index
  %inside = index.cmp ult,%column,%columns : index
  scf.if %inside {
    %origin = index.constant 0 : offset
    %y = buffer.view %product[%origin] : buffer -> view<[%columns]xf32>
    %flags = buffer.view %classification[%origin] : buffer -> view<[%columns]xi32>
    %value = view.load %y[%column] : view<[%columns]xf32> -> f32
    %bits = scalar.bitcast %value : f32 to i32
    %mask = scalar.constant 2139095040 : i32
    %exponent = scalar.andi %bits,%mask : i32
    %nonfinite = scalar.cmpi eq,%exponent,%mask : i32
    %zero = scalar.constant 0 : i32
    %one = scalar.constant 1 : i32
    %flag = scf.select %nonfinite,%one,%zero : i32
    view.store %flag,%flags[%column] : i32,view<[%columns]xi32>
    %clear = scalar.constant 0.0 : f32
    view.store %clear,%y[%column] : f32,view<[%columns]xf32>
  }
  kernel.return
}
"""


def codec(tag):
    if tag == 30:
        words = (
            0,
            0x8000,
            0x3300,
            0x3380,
            0x3400,
            0x387F,
            0x3880,
            0x3F80,
            0x3F81,
            0xBF81,
            0x477F,
            0x4780,
            0xC780,
            0x0080,
            0x7F7F,
            0x8080,
        )
        wire = struct.pack("<16H", *words)
    else:
        words = (
            0,
            0x80000000,
            0x33000000,
            0x33800000,
            0x34000000,
            0x387FC000,
            0x38800000,
            0x3F801000,
            0x3F803000,
            0xBF801000,
            0x477FE000,
            0x477FF000,
            0xC7800000,
            0x00800000,
            0x7F7FFFFF,
            0x80800000,
        )
        wire = struct.pack("<16I", *words)
    item = 2 if tag == 30 else 4
    expected = b"".join(
        struct.pack("<e", half(decode(tag, wire[i * item : (i + 1) * item])))
        for i in range(16)
    )
    name = f"raw_half_codec_t{tag}"
    code = f"""
kernel.def @{name}.probe() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%weight:buffer,%product:buffer,%stride:buffer) {{
  %tag = index.constant {tag} : index
  %row = index.constant 32 : offset
  %column = index.constant 16 : index
  %origin = index.constant 0 : offset
  %values = template.apply<@ggml.qk.f16_fma16>(%tag,%weight,%row,%column) : (index,buffer,offset,index) -> (vector<16xf16>)
  %bits = vector.bitcast %values : vector<16xf16> to vector<32xi8>
  %out = buffer.view %product[%origin] : buffer -> view<32xi8>
  vector.store %bits,%out[0] : vector<32xi8>,view<32xi8>
  %stride_v = buffer.view %stride[%origin] : buffer -> view<1xi32>
  %stride_offset = template.apply<@ggml.qk.f16_block_bytes>(%tag) : (index) -> (offset)
  %stride_value = index.cast %stride_offset : offset to i32
  view.store %stride_value,%stride_v[0] : i32,view<1xi32>
  kernel.return
}}
"""
    prefix = 32 + 16 * item
    storage = b"\x77" * prefix + wire + b"\x66" * 32
    return code + scenario(
        name,
        [
            ("weight", "i8", len(storage), -55),
            ("product", "i8", 32, -33),
            ("stride", "i32", 1, -99),
        ],
        {"weight": storage},
        {"product": expected, "stride": pack([256 * item], "i")},
        f"  kernel.launch @{name}.probe[](%weight,%product,%stride) : [](buffer,buffer,buffer)\n",
    )


def negatives():
    text = DECL + fixture_config(tokens=512)
    cells = [
        ("tag2", 2, 17, 256, 64, 32768, 1, 4, False),
        ("quantized_tag12", 12, 17, 256, 64, 32768, 1, 4, False),
    ]
    for tag in (0, 30):
        size = 256 * 64 * (4 if tag == 0 else 2)
        cells += [
            (f"t{tag}_" + name, tag, c, k, n, b, d, f, p)
            for name, c, k, n, b, d, f, p in (
                ("capacity16", 16, 256, 64, size, 1, 4, False),
                ("width128", 17, 128, 64, size // 2, 1, 4, False),
                ("columns63", 17, 256, 63, size // 64 * 63, 1, 4, False),
                ("bytes", 17, 256, 64, size - 2, 1, 4, False),
                ("depth0", 17, 256, 64, size, 0, 4, False),
                ("factor0", 17, 256, 64, size, 1, 0, False),
                ("physical17", 17, 256, 64, size, 1, 4, True),
                ("physical576", 576, 256, 64, size, 1, 4, True),
            )
        ]
    # Public kernel bindings retain the old K256 contract independently of
    # the operation wrapper and the new generic contraction's broader domain.
    cells += [
        (
            f"direct_t{tag}_width128",
            tag,
            64,
            128,
            64,
            128 * 64 * (4 if tag == 0 else 2),
            1,
            4,
            "identity" if tag == 1 else "direct",
        )
        for tag in (0, 1, 30)
    ]
    for name, tag, c, k, n, b, d, f, prepared in cells:
        command = f"""  %C = index.constant {c} : index
  %K = index.constant {k} : index
  %N = index.constant {n} : index
  %B = index.constant {b} : index
  %tag = index.constant {tag} : index
  %depth = index.constant {d} : index
  %factor = index.constant {f} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
"""
        if prepared == "direct":
            command += "  kernel.launch @llm.platform.raw_scaled_f16_store[%tag,%C,%K,%N,%depth,%factor](%tag,%C,%K,%N,%depth,%factor,%count,%input,%scales,%weight,%product) : [index,index,index,index,index,index](index,index,index,index,index,index,buffer,buffer,buffer,buffer,buffer)\n"
        elif prepared == "identity":
            command += "  kernel.launch @llm.platform.raw_f16_scaled_store[%C,%K,%N,%depth,%factor](%C,%K,%N,%depth,%factor,%count,%input,%scales,%weight,%product) : [index,index,index,index,index](index,index,index,index,index,buffer,buffer,buffer,buffer,buffer)\n"
        elif prepared:
            command += "  template.apply<@llm.projection.raw_scaled_f16_prepared>(%tag,%C,%K,%N,%B,%depth,%factor,%count,%input,%scales,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,buffer)\n"
        else:
            command += "  template.apply<@llm.projection.raw_scaled_f16_matrix>(%C,%K,%N,%tag,%B,%depth,%factor,%count,%input,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
        text += scenario(
            "reject_raw_half_" + name,
            [
                ("input", "f32", c * k, 0.0),
                ("weight", "i8", b, 0),
                ("scales", "f32", c * 2, 0.0),
                ("count", "i32", 3, 0),
                ("product", "f32", ((c + 63) // 64 * 64) * n, -888.0),
            ],
            {},
            {},
            command,
        )
    return text


def emit(mode):
    text = DECL + fixture_config(tokens=512)
    if mode == "negative":
        return negatives()
    if mode == "codec":
        return text + codec(30) + codec(0)
    if mode == "range":
        return (
            text
            + CLASSIFY
            + "".join(
                fixture(tag, 64, active, prepared=True, overflow=True)
                for tag in (30, 0)
                for active in (0, 1)
            )
            + "".join(
                fixture(tag, 1, 1, baseline=True, overflow=True)
                + fixture(tag, 64, 1, prepared=True, underflow=True)
                + fixture(tag, 1, 1, baseline=True, underflow=True)
                for tag in (30, 0)
            )
        )
    for tag in (30, 0):
        for active in (0, 1, 17, 63, 64):
            text += fixture(tag, 64, active, prepared=True)
        text += fixture(
            tag, 64, 17, width=512, columns=128, prepared=True, depth=2, factor=1
        )
        for capacity in (17, 128):
            for active in (0, 1, capacity - 1, capacity):
                text += fixture(tag, capacity, active)
        text += fixture(tag, 512, 511, prepared=True, depth=2, factor=1)
        text += fixture(tag, 512, 511, depth=2, factor=1)
        for c in (1, 16):
            text += fixture(tag, c, c, baseline=True)
        width, columns = 1536, (8960 if tag == 30 else 256)
        text += fixture(tag, 17, 17, width, columns)
        text += fixture(tag, 17, 17, width, columns, baseline=True)
        text += fixture(tag, 64, 17, width, columns, prepared=True)
        text += fixture(tag, 64, 17, width, columns, prepared=True, depth=2, factor=1)
    text += fixture(1, 17, 17)
    text += fixture(1, 17, 17, baseline=True)
    text += fixture(1, 64, 17, prepared=True)
    text += fixture(1, 64, 17, prepared=True, depth=2, factor=1)
    return text


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit(sys.argv[2] if len(sys.argv) > 2 else "finite"))
