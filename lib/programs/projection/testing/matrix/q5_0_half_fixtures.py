#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent Q5_0 signed-code, metadata and half-rounding wire anchors."""

from pathlib import Path
import struct
import sys

from canonical_fixtures import fixture_config
from preparation_subjects_fixtures import scenario


def fixture(width, rows):
    """Encode logical anchors; the oracle never decodes the packed result."""
    wire = bytearray(b"\x53\xa7")  # Deliberately two-byte, not dword, row origin.
    codes, scales, values = bytearray(), bytearray(), bytearray()
    rounding_witness = False
    scale_bits = (0x3555, 0xB092, 0x3C01, 0x8000, 0x0001, 0x6800)
    for row in range(rows):
        for block in range(width // 32):
            bits = scale_bits[(row * 3 + block) % len(scale_bits)]
            scale_bytes = struct.pack("<H", bits)
            scale = struct.unpack("<e", scale_bytes)[0]
            # Distinct low/high nibble permutations and mixed fifth-bit planes.
            # Each nibble occurs twice with opposite fifth bits: all 32 codes.
            shift = row * 11 + block * 5
            low = [(j * 7 + shift) % 16 for j in range(16)]
            high_nibbles = [(j * 3 + shift + 5) % 16 for j in range(16)]
            fifth = lambda nibble: (nibble ^ (nibble >> 2) ^ row ^ block) & 1
            unsigned = [nibble + 16 * fifth(nibble) for nibble in low]
            unsigned += [nibble + 16 * (1 - fifth(nibble)) for nibble in high_nibbles]
            signed = [code - 16 for code in unsigned]
            assert set(signed) == set(range(-16, 16))
            assert all((unsigned[j] & 15) != (unsigned[j + 16] & 15) for j in range(16))
            high = sum(((code >> 4) & 1) << j for j, code in enumerate(unsigned))
            wire.extend(scale_bytes + struct.pack("<I", high))
            wire.extend(
                (unsigned[j] & 15) | ((unsigned[j + 16] & 15) << 4) for j in range(16)
            )
            codes.extend(code & 255 for code in signed)
            scales.extend(scale_bytes * 2)
            for code in signed:
                exact = code * scale
                rounded = struct.pack("<e", exact)
                rounding_witness |= struct.unpack("<e", rounded)[0] != exact
                values.extend(rounded)
    wire.extend(b"\xd3\x17\x6b\xa2\x84\x39")
    assert rounding_witness
    return bytes(wire), bytes(codes), bytes(scales), bytes(values)


def emit(output):
    text = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        fixture_config(tokens=512),
    ]
    text.append(
        """func.decl @ggml.q5_0.codes16(%w:buffer,%origin:offset,%column:index) -> (vector<16xi8>,f16)
func.decl @ggml.q5_0.f16_values16(%w:buffer,%origin:offset,%column:index) -> (vector<16xf16>)
template.decl @ggml.qk.f16_fma16(%tag:index,%w:buffer,%origin:offset,%column:index) -> (vector<16xf16>)
"""
    )
    for width, rows in ((32, 2), (96, 3), (2112, 2)):
        wire, codes, scales, values = fixture(width, rows)
        name = f"q5_0_half_k{width}_n{rows}"
        elements = width * rows
        fragments = elements // 16
        text.append(f"""kernel.def @{name}.kernel(%groups:index) {{
  %one = index.constant 1 : index
  %threads = index.constant 64 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch(%weight:buffer,%codes:buffer,%scales:buffer,%values:buffer,%adapter:buffer) {{
  %zero = index.constant 0 : offset
  %base = index.constant 2 : offset
  %tag = index.constant 6 : index
  %sixteen = index.constant 16 : index
  %per_row = index.constant {width // 16} : index
  %row_bytes = index.constant {width // 32 * 22} : offset
  %fragments = index.constant {fragments} : index
  %step = index.constant 64 : index
  %thread = kernel.workitem.id<x> : index
  %cv = buffer.view %codes[%zero] : buffer -> view<{elements}xi8>
  %sv = buffer.view %scales[%zero] : buffer -> view<{fragments}xf16>
  %vv = buffer.view %values[%zero] : buffer -> view<{elements}xf16>
  %av = buffer.view %adapter[%zero] : buffer -> view<{elements}xf16>
  scf.for %fragment = [%thread to %fragments step %step] {{
    %row = index.div %fragment,%per_row : index
    %within = index.rem %fragment,%per_row : index
    %row_add = index.scale %row,%row_bytes : index,offset -> offset
    %origin = index.add %base,%row_add : offset
    %column = index.mul %within,%sixteen : index
    %out = index.mul %fragment,%sixteen : index
    %c,%d = func.call @ggml.q5_0.codes16(%weight,%origin,%column) : (buffer,offset,index) -> (vector<16xi8>,f16)
    %v = func.call @ggml.q5_0.f16_values16(%weight,%origin,%column) : (buffer,offset,index) -> (vector<16xf16>)
    %a = template.apply<@ggml.qk.f16_fma16>(%tag,%weight,%origin,%column) : (index,buffer,offset,index) -> (vector<16xf16>)
    vector.store %c,%cv[%out] : vector<16xi8>,view<{elements}xi8>
    view.store %d,%sv[%fragment] : f16,view<{fragments}xf16>
    vector.store %v,%vv[%out] : vector<16xf16>,view<{elements}xf16>
    vector.store %a,%av[%out] : vector<16xf16>,view<{elements}xf16>
  }}
  kernel.return
}}
""")
        text.append(
            scenario(
                name,
                [
                    ("weight", "i8", len(wire), -71),
                    ("codes", "i8", elements, -99),
                    ("scales", "f16", fragments, -99.0),
                    ("values", "f16", elements, -99.0),
                    ("adapter", "f16", elements, -99.0),
                ],
                {"weight": wire},
                {"codes": codes, "scales": scales, "values": values, "adapter": values},
                f"  %one = index.constant 1 : index\n  kernel.launch @{name}.kernel[%one](%weight,%codes,%scales,%values,%adapter) : [index](buffer,buffer,buffer,buffer,buffer)\n",
            )
        )
    Path(output).write_text("".join(text))


if __name__ == "__main__":
    emit(sys.argv[1])
