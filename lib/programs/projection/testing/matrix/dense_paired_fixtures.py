#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent half-policy paired products; inputs/oracles, no substitute kernel."""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weight_row(m, tag, width, channel, operand, overflow=False):
    result = bytearray()
    for block in range(width // 256):
        packet = m.block_bytes(
            tag, channel + operand + block, 17 + 34 * operand + 2 * (block % 2)
        )
        if overflow:
            struct.pack_into("<e", packet, 0 if tag == 12 else 208, 4096.0)
        result.extend(packet)
    return bytes(result)


def repeated_rows(out, symbol, rows, columns, origin):
    """Four independent encoded row classes at real row stride and base offset."""
    for channel, data in enumerate(rows):
        out.add(f'global.rodata.def @{symbol}.c{channel} = bytes("{data.hex()}")')
    out.func(symbol, ["destination"])
    out.add(
        f"  %zero=index.constant 0:index\n  %one=index.constant 1:index\n  %four=index.constant 4:index\n  %sixteen=index.constant 16:index\n  %N=index.constant {columns}:index\n  %base=index.constant {origin}:offset"
    )
    for channel, data in enumerate(rows):
        size = len(data)
        out.add(f"""  %blob{channel}=global.load @{symbol}.c{channel}:buffer
  %source{channel}=buffer.view %blob{channel}[%origin]:buffer -> view<{size}xi8>
  %start{channel}=index.constant {channel}:index
  %stride{channel}=index.constant {size}:offset
  %bulk{channel}=index.constant {size//16*16}:index
  %end{channel}=index.constant {size}:index
  scf.for %row{channel}=[%start{channel} to %N step %four] {{
    %offset{channel}=index.scale %row{channel},%stride{channel}:index,offset -> offset
    %at{channel}=index.add %base,%offset{channel}:offset
    %target{channel}=buffer.view %destination[%at{channel}]:buffer -> view<{size}xi8>
    scf.for %i{channel}=[%zero to %bulk{channel} step %sixteen] {{
      %value{channel}=vector.load %source{channel}[%i{channel}]:view<{size}xi8> -> vector<16xi8>
      vector.store %value{channel},%target{channel}[%i{channel}]:vector<16xi8>,view<{size}xi8>
    }}
    scf.for %tail{channel}=[%bulk{channel} to %end{channel} step %one] {{
      %byte{channel}=view.load %source{channel}[%tail{channel}]:view<{size}xi8> -> i8
      view.store %byte{channel},%target{channel}[%tail{channel}]:i8,view<{size}xi8>
    }}
  }}""")
    out.end()


def expected(h, m, tag, packet, width, parity):
    block_size = {12: 144, 14: 210}[tag]
    return h.F(
        math.fsum(
            m.f16(m.input_value(parity, k, False))
            * m.stage_weight(
                packet[k // 256 * block_size : (k // 256 + 1) * block_size],
                tag,
                k % 256,
            )
            for k in range(width)
        )
    )


def emit_case(
    out,
    h,
    m,
    tag,
    up_tag,
    capacity,
    active,
    width,
    columns,
    prepared,
    factor=4,
    overflow=False,
):
    rows = (capacity + 63) // 64 * 64
    name = (
        f"pair_g{tag}_u{up_tag}_{'prepared' if prepared else 'complete'}_k{width}_n{columns}_f{factor}_c{rows}_a{active}"
        + ("_overflow" if overflow else "")
    )
    gates = [weight_row(m, tag, width, channel, 0, overflow) for channel in range(4)]
    ups = [weight_row(m, up_tag, width, channel, 1, overflow) for channel in range(4)]
    gb, ub = len(gates[0]) * columns, len(ups[0]) * columns
    repeated_rows(out, name + ".gate", gates, columns, 16)
    repeated_rows(out, name + ".up", ups, columns, 32)
    input_rows = rows if prepared else capacity
    args = ["input", "scale", "gate", "up", "count", "output"]
    out.func(name + ".init", args)
    out.add(
        f"  func.call @{name}.gate(%gate):(buffer)\n  func.call @{name}.up(%up):(buffer)"
    )
    out.add(f"""  %zero=index.constant 0:index
  %one=index.constant 1:index
  %two=index.constant 2:index
  %three=index.constant 3:index
  %seven=index.constant 7:index
  %A=index.constant {active}:index
  %K=index.constant {width}:index
  %source=buffer.view %input[%origin]:buffer -> view<{input_rows}x{width}x{'f16' if prepared else 'f32'}>
  %scales=buffer.view %scale[%origin]:buffer -> view<{rows}x2xf32>
  %counts=buffer.view %count[%origin]:buffer -> view<3xi32>
  %active=scalar.constant {active}:i32
  view.store %active,%counts[%zero]:i32,view<3xi32>
  scf.for %row=[%zero to %A step %one] {{
    %parity=index.rem %row,%two:index
    %first=index.cmp eq,%parity,%zero:index
    %s0=scalar.constant 2.0:f32
    %s1=scalar.constant 4.0:f32
    %r0=scalar.constant 0.5:f32
    %r1=scalar.constant 0.25:f32
    %scale=scf.select %first,%s0,%s1:f32
    %inverse=scf.select %first,%r0,%r1:f32
    view.store %scale,%scales[%row,%zero]:f32,view<{rows}x2xf32>
    view.store %inverse,%scales[%row,%one]:f32,view<{rows}x2xf32>
    scf.for %column=[%zero to %K step %one] {{
      %shift=index.mul %parity,%three:index
      %ordinal=index.add %column,%shift:index
      %phase=index.rem %ordinal,%seven:index
      %phase32=index.cast %phase:index to i32
      %bias=scalar.constant 3:i32
      %signed=scalar.subi %phase32,%bias:i32
      %value0=scalar.sitofp %signed:i32 to f32
      %unit=scalar.constant 0.17:f32
      %value=scalar.mulf %value0,%unit:f32""")
    if prepared:
        out.add(
            "      %scaled=scalar.mulf %value,%scale:f32\n      %half=scalar.fptrunc %scaled:f32 to f16"
        )
    out.add(
        f"      view.store %{'half' if prepared else 'value'},%source[%row,%column]:{'f16' if prepared else 'f32'},view<{input_rows}x{width}x{'f16' if prepared else 'f32'}>\n    }}\n  }}"
    )
    out.end()
    out.func(name + ".expected", args)
    out.add(f"""  %zero=index.constant 0:index
  %one=index.constant 1:index
  %two=index.constant 2:index
  %four=index.constant 4:index
  %rows=index.constant {rows}:index
  %N=index.constant {columns}:index
  %A=index.constant {active}:index
  %destination=buffer.view %output[%origin]:buffer -> view<{rows}x{columns}xf32>
  %z=scalar.constant 0.0:f32
  scf.for %row=[%zero to %rows step %one] {{
    %parity=index.rem %row,%two:index
    %first=index.cmp eq,%parity,%zero:index
    %live=index.cmp ult,%row,%A:index
    scf.for %column=[%zero to %N step %one] {{
      %phase=index.rem %column,%four:index""")
    for channel in range(4):
        values = []
        for parity in range(2):
            if overflow:
                values.append(0.0)
            else:
                g = expected(h, m, tag, gates[channel], width, parity)
                u = expected(h, m, up_tag, ups[channel], width, parity)
                values.append(h.F(h.F(g / (1 + math.exp(-g))) * u))
        out.add(
            f"      %c{channel}=index.constant {channel}:index\n      %is{channel}=index.cmp eq,%phase,%c{channel}:index\n      %p0c{channel}=scalar.constant {values[0]!r}:f32\n      %p1c{channel}=scalar.constant {values[1]!r}:f32\n      %v{channel}=scf.select %first,%p0c{channel},%p1c{channel}:f32"
        )
    out.add("""      %v01=scf.select %is0,%v0,%v1:f32
      %v23=scf.select %is2,%v2,%v3:f32
      %low=index.cmp ult,%phase,%two:index
      %active_value=scf.select %low,%v01,%v23:f32""")
    if overflow:
        out.add(
            "      %nanbits=scalar.constant 2143289344:i32\n      %nan=scalar.bitcast %nanbits:i32 to f32"
        )
    out.add(
        f"      %value=scf.select %live,%{'nan' if overflow else 'active_value'},%z:f32\n      view.store %value,%destination[%row,%column]:f32,view<{rows}x{columns}xf32>\n    }}\n  }}"
    )
    out.end()
    constants = f"""  %C=index.constant {capacity}:index
  %M=index.constant {rows}:index
  %K=index.constant {width}:index
  %N=index.constant {columns}:index
  %gt=index.constant {tag}:index
  %ut=index.constant {up_tag}:index
  %gb=index.constant {gb}:index
  %ub=index.constant {ub}:index
  %depth=index.constant 1:index
  %factor=index.constant {factor}:index
  %go=index.constant 16:offset
  %uo=index.constant 32:offset
  %gate_view=buffer.view %gate[%go]:buffer -> view<{gb}xi8>
  %up_view=buffer.view %up[%uo]:buffer -> view<{ub}xi8>
"""
    if prepared:
        actual = (
            "  template.apply<@llm.projection.scaled_f16_pair>(%M,%K,%N,%gt,%ut,%gb,%ub,%depth,%factor,%count,%input,%scale,%gate_view,%up_view,%output):(index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,view<"
            + str(gb)
            + "xi8>,view<"
            + str(ub)
            + "xi8>,buffer)"
        )
    else:
        actual = (
            "  template.apply<@llm.projection.paired_matrix>(%C,%K,%N,%gt,%ut,%gb,%ub,%depth,%factor,%count,%input,%gate_view,%up_view,%output):(index,index,index,index,index,index,index,index,index,buffer,buffer,view<"
            + str(gb)
            + "xi8>,view<"
            + str(ub)
            + "xi8>,buffer)"
        )
    out.command(name + ".actual", args, constants + actual)
    out.scenario(
        name,
        [
            ("input", input_rows * width, "f16" if prepared else "f32", -777.0),
            ("scale", rows * 2, "f32", 0.0),
            ("gate", gb + 32, "i8", 99),
            ("up", ub + 48, "i8", 99),
            ("count", 3, "i32", 0),
            ("output", rows * columns, "f32", -991.0),
        ],
        ["output"],
        approx={"output": (0.0005, 0.002)},
    )
    if (
        capacity == 128
        and width == 256
        and active == 65
        and not overflow
        and factor == 4
    ):
        out.add(f"check.benchmark<@{name}> @bench_{name}")


def main():
    # Explicit paths disambiguate the two independent helpers named fixtures.py.
    matrix_path, routed_path, raw_path, config_path, destination = sys.argv[1:]
    sys.path.insert(0, str(Path(config_path).parent))
    m = load(matrix_path, "matrix_anchors")
    h = load(routed_path, "scenario_helpers")
    out = h.Emit()
    out.add(
        "template.decl @llm.projection.scaled_f16_pair(%M:index,%K:index,%N:index,%gt:index,%ut:index,%gb:index,%ub:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%scale:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)\ntemplate.decl @llm.projection.paired_matrix(%C:index,%K:index,%N:index,%gt:index,%ut:index,%gb:index,%ub:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)"
    )
    for gt, ut in [(12, 12), (12, 14), (14, 14)]:
        for prepared in (False, True):
            for capacity, active in [
                (17, 1),
                (64, 63),
                (128, 0),
                (128, 64),
                (128, 65),
                (512, 511),
                (512, 512),
            ]:
                emit_case(out, h, m, gt, ut, capacity, active, 256, 64, prepared)
        for factor in (1, 2, 3):
            emit_case(out, h, m, gt, ut, 17, 1, 256, 64, True, factor)
    for gt, ut, width, columns in [(12, 14, 2048, 7680), (14, 14, 1024, 3584)]:
        for prepared in (False, True):
            emit_case(out, h, m, gt, ut, 17, 2, width, columns, prepared)
    emit_case(out, h, m, 12, 14, 128, 1, 256, 64, True, overflow=True)
    emit_case(out, h, m, 14, 14, 128, 1, 256, 64, False, overflow=True)
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
