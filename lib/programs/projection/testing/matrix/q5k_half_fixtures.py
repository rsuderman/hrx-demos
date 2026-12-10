#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent logical Q5_K anchors for raw half fragments and bulk matrices."""

import functools
import math
from pathlib import Path
import struct
import sys

from canonical_fixtures import fixture_config
from preparation_subjects_fixtures import scenario


def rounded(value, kind="e"):
    return struct.unpack("<" + kind, struct.pack("<" + kind, value))[0]


def pack(values, kind):
    return b"".join(struct.pack("<" + kind, value) for value in values)


@functools.lru_cache(maxsize=None)
def weight(channel, width, exact=False):
    wire, values = bytearray(), []
    for block in range(width // 256):
        scales = [(g * 9 + channel * 7 + block * 3) % 64 for g in range(8)]
        minima = [(g * 5 + channel + block * 11) % 64 for g in range(8)]
        if exact:
            # Keep the fallback witness identical under F32 and half policies.
            # Every code*scale is <=1953, exactly representable in binary16.
            minima = [0] * 8
        d = 2 ** (channel % 3) / 65536 if exact else rounded((channel % 3 + 1) / 7001)
        dm = (block % 3 + 1) / 8192 if exact else rounded((block % 3 + 1) / 9001)
        header = bytearray(12)
        for g in range(4):
            header[g] = scales[g] | ((scales[g + 4] >> 4) << 6)
            header[g + 4] = minima[g] | ((minima[g + 4] >> 4) << 6)
            header[g + 8] = (scales[g + 4] & 15) | ((minima[g + 4] & 15) << 4)
        high, low = bytearray(32), bytearray(128)
        for j in range(256):
            group, lane = divmod(j, 32)
            code = (j * 11 + channel * 7 + block * 13) % 32
            high[lane] |= (code >> 4) << group
            low[(group // 2) * 32 + lane] |= (code & 15) << (4 * (group % 2))
            # Half metadata conversion, then one fused half multiply-add.
            values.append(
                rounded(
                    code * rounded(d * scales[group]) + rounded(-dm * minima[group])
                )
            )
        wire.extend(struct.pack("<ee", d, dm) + header + high + low)
    return bytes(wire), tuple(values)


def activation(row, column):
    return rounded(
        ((column % 11 - 5) / 8 + (1 / 4096 if column % 4 == 0 else 0)) * (row % 3 + 1),
        "f",
    )


@functools.lru_cache(maxsize=None)
def product(row, channel, width):
    return math.fsum(
        rounded(activation(row, k)) * v for k, v in enumerate(weight(channel, width)[1])
    )


def emit(output):
    text = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        fixture_config(tokens=512),
        """
template.decl @ggml.qk.f16_fma16(%tag:index,%w:buffer,%origin:offset,%column:index) -> (vector<16xf16>)
template.decl @llm.projection.q5k_matrix(%C:index,%K:index,%N:index,%B:index,%count:buffer,%input:buffer,%w:view<[%B]xi8>,%output:buffer)
""",
    ]
    width, channels, origin = 768, 3, 4
    wire = (
        b"\x53\xa7\x19\x81"
        + b"".join(weight(c, width)[0] for c in range(channels))
        + b"\xd3\x17\x6b\xa2"
    )
    values = pack([v for c in range(channels) for v in weight(c, width)[1]], "e")
    name = "q5k_half_fragments"
    text.append(f"""kernel.def @{name}.kernel(%groups:index) {{
  %one = index.constant 1 : index
  %threads = index.constant 64 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch(%weight:buffer,%values:buffer) {{
  %zero = index.constant 0 : offset
  %base = index.constant {origin} : offset
  %tag = index.constant 13 : index
  %sixteen = index.constant 16 : index
  %per_row = index.constant {width // 16} : index
  %row_bytes = index.constant {width // 256 * 176} : offset
  %fragments = index.constant {width * channels // 16} : index
  %step = index.constant 64 : index
  %thread = kernel.workitem.id<x> : index
  %out_view = buffer.view %values[%zero] : buffer -> view<{width * channels}xf16>
  scf.for %fragment = [%thread to %fragments step %step] {{
    %row = index.div %fragment,%per_row : index
    %within = index.rem %fragment,%per_row : index
    %add = index.scale %row,%row_bytes : index,offset -> offset
    %origin = index.add %base,%add : offset
    %column = index.mul %within,%sixteen : index
    %out = index.mul %fragment,%sixteen : index
    %v = template.apply<@ggml.qk.f16_fma16>(%tag,%weight,%origin,%column) : (index,buffer,offset,index) -> (vector<16xf16>)
    vector.store %v,%out_view[%out] : vector<16xf16>,view<{width * channels}xf16>
  }}
  kernel.return
}}
""")
    text.append(
        scenario(
            name,
            [
                ("weight", "i8", len(wire), -71),
                ("values", "f16", width * channels, -99.0),
            ],
            {"weight": wire},
            {"values": values},
            f"  %one = index.constant 1 : index\n  kernel.launch @{name}.kernel[%one](%weight,%values) : [index](buffer,buffer)\n",
        )
    )
    cases = [(17, a, 256, 64) for a in (0, 1, 16, 17)]
    cases += [(65, a, 512, 128) for a in (0, 1, 63, 64, 65)]
    cases += [(64, 64, 256, 64), (128, 29, 256, 64), (512, 1, 256, 64)]
    cases = [(*case, "ordinary") for case in cases]
    cases += [(1, 1, 256, 64, "small"), (16, 3, 256, 64, "small")]
    cases += [(17, 1, 256, 64, "scaled"), (17, 0, 256, 64, "overflow")]
    for capacity, active, width, channels, mode in cases:
        padded = capacity if capacity <= 16 else (capacity + 63) // 64 * 64
        name = f"q5k_half_c{capacity}_a{active}_k{width}_n{channels}_{mode}"
        wire = b"".join(weight(c, width, mode == "small")[0] for c in range(channels))
        if mode == "overflow":
            block = (
                struct.pack("<ee", 65504, 0)
                + bytes([63] * 4 + [0] * 4 + [15] * 4)
                + bytes(32)
                + bytes([17] * 128)
            )
            wire = block * (channels * width // 256)

        def source_value(row, k):
            if mode == "small":
                code = 127 if k % 32 == 0 else (k * 17 + row * 5) % 255 - 127
                return code / 128
            return activation(row, k) * (2**20 if mode == "scaled" else 1)

        @functools.lru_cache(maxsize=None)
        def expected_product(row, channel):
            if mode == "small":
                return math.fsum(
                    source_value(row, k) * v
                    for k, v in enumerate(weight(channel, width, True)[1])
                )
            return product(row % 3, channel, width) * (2**20 if mode == "scaled" else 1)

        source = pack(
            [source_value(r, k) for r in range(capacity) for k in range(width)], "f"
        )
        expected = pack(
            [
                expected_product(r, c) if r < active else 0.0
                for r in range(padded)
                for c in range(channels)
            ],
            "f",
        )
        text.append(
            scenario(
                name,
                [
                    ("count", "i32", 3, -7),
                    ("input", "f32", capacity * width, -99.0),
                    ("weight", "i8", len(wire), -71),
                    ("product", "f32", padded * channels, -99.0),
                ],
                {
                    "count": struct.pack("<iii", active, 0, 0),
                    "input": source,
                    "weight": wire,
                },
                {"product": expected},
                f"""  %zero = index.constant 0 : offset
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {channels} : index
  %B = index.constant {len(wire)} : index
  %w = buffer.view %weight[%zero] : buffer -> view<{len(wire)}xi8>
  template.apply<@llm.projection.q5k_matrix>(%C,%K,%N,%B,%count,%input,%w,%product) : (index,index,index,index,buffer,buffer,view<{len(wire)}xi8>,buffer)
""",
                approximate=("product",),
                inactive=(padded - active) * channels,
            )
        )
    Path(output).write_text("".join(text))


if __name__ == "__main__":
    emit(sys.argv[1])
