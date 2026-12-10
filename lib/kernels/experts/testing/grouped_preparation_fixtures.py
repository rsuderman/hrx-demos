#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exact gathered rows, interior holes, inactive assignments and K1152 tails."""

from pathlib import Path
import sys
import math
import struct
import importlib.util


def emit():
    text = [
        """kernel.decl @llm.experts.prepare_grouped_scaled_f16(%T:index,%R:index,%K:index) launch(%T:index,%R:index,%K:index,%grouped:i1,%count:buffer,%map:buffer,%input:buffer,%scales:buffer,%output:buffer)
"""
    ]
    for width, rows, tokens, active, grouped in [
        (2304, 128, 17, 2, False),
        (1152, 128, 17, 2, True),
        (1152, 6016, 512, 1, True),
        (2304, 32, 1, 0, False),
    ]:
        name = f"grouped_k{width}_r{rows}_n{active}"
        source_rows = rows if grouped else tokens
        # Deliberately include out-of-domain and valid-but-inactive assignments.
        assignments = {0: 0, rows // 2: 7, rows - 1: 8, 1: 8 * tokens, 2: 24}
        if rows > 513:
            assignments.update({512: 2, 513: 3})
        valid = {r: a for r, a in assignments.items() if a < 8 * active}
        text.append(
            f"""func.def @{name}.init(%count:buffer,%map:buffer,%input:buffer,%scales:buffer,%output:buffer) {{
  %o=index.constant 0:offset
  %cv=buffer.view %count[%o]:buffer -> view<3xi32>
  %mv=buffer.view %map[%o]:buffer -> view<{rows}xi32>
  %iv=buffer.view %input[%o]:buffer -> view<{source_rows}x{width}xf32>
  %n=scalar.constant {active}:i32
  view.store %n,%cv[0]:i32,view<3xi32>
"""
        )
        for row, assignment in assignments.items():
            text.append(
                f"  %a{row}=scalar.constant {assignment}:i32\n  view.store %a{row},%mv[{row}]:i32,view<{rows}xi32>\n"
            )
        text.append(f"""  %zero=index.constant 0:index
  %one=index.constant 1:index
  %seven=index.constant 7:index
  %end=index.constant {width}:index
  %last=index.constant {width-1}:index
""")
        for row in sorted({r if grouped else a // 8 for r, a in valid.items()}):
            text.append(f"""  %bias{row}=scalar.constant {3-row%5}:i32
  %unit{row}=scalar.constant {32768.0 * 2**(row%3)}:f32
  %peak{row}=scalar.constant {1048576.0 * 2**(row%3)}:f32
  scf.for %c=[%zero to %end step %one] {{
    %phase=index.rem %c,%seven:index
    %phase32=index.cast %phase:index to i32
    %signed=scalar.subi %phase32,%bias{row}:i32
    %v=scalar.sitofp %signed:i32 to f32
    %regular=scalar.mulf %v,%unit{row}:f32
    %tail=index.cmp eq,%c,%last:index
    %value=scf.select %tail,%peak{row},%regular:f32
    view.store %value,%iv[{row},%c]:f32,view<{source_rows}x{width}xf32>
  }}
""")
        text.append("  func.return\n}\n")
        text.append(
            f"""command.def @{name}.actual() launch(%count:buffer,%map:buffer,%input:buffer,%scales:buffer,%output:buffer) {{
  %T=index.constant {tokens}:index
  %R=index.constant {rows}:index
  %K=index.constant {width}:index
  %g=scalar.constant {str(grouped).lower()}:i1
  kernel.launch @llm.experts.prepare_grouped_scaled_f16[%T,%R,%K](%T,%R,%K,%g,%count,%map,%input,%scales,%output):[index,index,index](index,index,index,i1,buffer,buffer,buffer,buffer,buffer)
  command.return
}}
func.def @{name}.expected(%count:buffer,%map:buffer,%input:buffer,%scales:buffer,%output:buffer) {{
  %o=index.constant 0:offset
  %sv=buffer.view %scales[%o]:buffer -> view<{rows}x2xf32>
  %ov=buffer.view %output[%o]:buffer -> view<{rows}x{width}xf16>
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %seven=index.constant 7:index
  %end=index.constant {width}:index
  %last=index.constant {width-1}:index
  %R=index.constant {rows}:index
  %bias0=scalar.constant 3:i32
  %scale0=scalar.constant 1.0:f32
  %inverse0=scalar.constant 1.0:f32
  %unit=scalar.constant 256.0:f32
  %peak=scalar.constant 8192.0:f32
  %scale=scalar.constant 0.0078125:f32
  %inverse=scalar.constant 128.0:f32
  %identity=scalar.constant 1.0:f32
  %z=scalar.constant 0.0:f32
  scf.for %r=[%zero to %R step %one] {{
    %live0=scalar.constant false:i1
"""
        )
        prev = "live0"
        for i, row in enumerate(valid):
            source = row if grouped else valid[row] // 8
            inverse = 128 * 2 ** (source % 3)
            text.append(f"""    %r{i}=index.constant {row}:index
    %match{i}=index.cmp eq,%r,%r{i}:index
    %live{i+1}=scalar.ori %{prev},%match{i}:i1
    %b{i}=scalar.constant {3-source%5}:i32
    %s{i}=scalar.constant {1.0/inverse}:f32
    %v{i}=scalar.constant {float(inverse)}:f32
    %bias{i+1}=scf.select %match{i},%b{i},%bias{i}:i32
    %scale{i+1}=scf.select %match{i},%s{i},%scale{i}:f32
    %inverse{i+1}=scf.select %match{i},%v{i},%inverse{i}:f32
""")
            prev = f"live{i+1}"
        final = len(valid)
        text.append(f"""    %s=scf.select %{prev},%scale{final},%identity:f32
    %inv=scf.select %{prev},%inverse{final},%identity:f32
    view.store %s,%sv[%r,0]:f32,view<{rows}x2xf32>
    view.store %inv,%sv[%r,1]:f32,view<{rows}x2xf32>
    scf.for %c=[%zero to %end step %one] {{
      %phase=index.rem %c,%seven:index
      %phase32=index.cast %phase:index to i32
      %signed=scalar.subi %phase32,%bias{final}:i32
      %v=scalar.sitofp %signed:i32 to f32
      %regular=scalar.mulf %v,%unit:f32
      %tail=index.cmp eq,%c,%last:index
      %expected=scf.select %tail,%peak,%regular:f32
      %value=scf.select %{prev},%expected,%z:f32
      %half=scalar.fptrunc %value:f32 to f16
      view.store %half,%ov[%r,%c]:f16,view<{rows}x{width}xf16>
    }}
  }}
  func.return
}}
check.scenario @{name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %count=check.generate.fill value(0):tensor<3xi32>
    %map=check.generate.fill value(-1):tensor<{rows}xi32>
    %input=check.generate.fill value(-777.0):tensor<{source_rows*width}xf32>
    %scales=check.generate.fill value(-13.0):tensor<{rows*2}xf32>
    %output=check.generate.fill value(-13.0):tensor<{rows*width}xf16>
    check.generate<@{name}.init>(%count,%map,%input,%scales,%output):(tensor<3xi32>,tensor<{rows}xi32>,tensor<{source_rows*width}xf32>,tensor<{rows*2}xf32>,tensor<{rows*width}xf16>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%count,%map,%input,%scales,%output):(tensor<3xi32>,tensor<{rows}xi32>,tensor<{source_rows*width}xf32>,tensor<{rows*2}xf32>,tensor<{rows*width}xf16>) -> () {{
      check.expect.bitwise actual(%scales) expected(%scales):tensor<{rows*2}xf32>
      check.expect.bitwise actual(%output) expected(%output):tensor<{rows*width}xf16>
      check.expect.bitwise actual(%input) expected(%input):tensor<{source_rows*width}xf32>
    }}
  }}
  check.return
}}
""")
    return "".join(text)


def emit_group64(paths):
    path = Path(paths["preparation_subjects_fixtures.py"])
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("group64_prep", path)
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    text = []
    for mode, width, fanout in (
        ("tokens", 2880, 4),
        ("tokens", 2816, 8),
        ("down", 2880, 4),
        ("down", 704, 8),
    ):
        grouped = mode == "down"
        rows, tokens = (128 if grouped else 4), 4
        ctor = "%M:index,%G:index" if grouped else "%M:index"
        launch = (
            "%M:index,%G:index,%count:buffer,%map:buffer,%input:buffer,%scales:buffer,%output:buffer"
            if grouped
            else "%M:index,%count:buffer,%input:buffer,%scales:buffer,%output:buffer"
        )
        text.append(
            f"kernel.decl @llm.experts.prepare_half_{mode}_{width}({ctor}) launch({launch})\n"
        )
        for active in (0, 1, 4, -1, 5):
            name = f"prepare_half_{mode}_{width}_a{active}".replace("-", "neg")
            assignments = [-1] * rows
            if grouped:
                assignments[0], assignments[1], assignments[2] = 0, tokens * fanout, -2
                assignments[63], assignments[64] = fanout, 4 * fanout - 1
            source = [math.nan] * (rows * width)
            result = [0.0] * (rows * width)
            factors = [1.0] * (rows * 2)
            for row in range(rows):
                live = 0 <= active <= tokens and (
                    0 <= assignments[row] < active * fanout if grouped else row < active
                )
                if not live:
                    continue
                values = [
                    ((c % 7) - 3) * 32768.0 * 2 ** (row % 3) for c in range(width)
                ]
                values[-1] = 1048576.0 * 2 ** (row % 3)
                if row == 0:
                    values = [0.0] * width
                if row == 3:
                    values[-1] = math.inf
                source[row * width : (row + 1) * width] = values
                maximum = max(map(abs, values))
                exponent = (
                    100
                    if math.isinf(maximum)
                    else (
                        min(100, max(0, math.floor(math.log2(maximum)) - 13))
                        if maximum
                        else 0
                    )
                )
                scale, inverse = 2.0**-exponent, 2.0**exponent
                factors[row * 2 : row * 2 + 2] = [scale, inverse]
                result[row * width : (row + 1) * width] = [
                    struct.unpack("<e", struct.pack("<e", v * scale))[0] for v in values
                ]
            buffers = [("count", "i32", 3, -99)]
            inputs = {"count": prep.bytes_of([active, 17, 23], "i")}
            if grouped:
                buffers.append(("map", "i32", rows, -99))
                inputs["map"] = prep.bytes_of(assignments, "i")
            buffers += [
                ("input", "f32", rows * width, -777.0),
                ("scales", "f32", rows * 2, -991.0),
                ("output", "f16", rows * width, -991.0),
            ]
            inputs["input"] = prep.bytes_of(source, "f")
            outputs = {
                "scales": prep.bytes_of(factors, "f"),
                "output": prep.bytes_of(result, "e"),
            }
            args = (
                "%M,%G,%count,%map,%input,%scales,%output"
                if grouped
                else "%M,%count,%input,%scales,%output"
            )
            shape = "index,index" if grouped else "index"
            types = (
                "index,index,buffer,buffer,buffer,buffer,buffer"
                if grouped
                else "index,buffer,buffer,buffer,buffer"
            )
            command = f"  %M=index.constant {tokens}:index\n %G=index.constant {rows}:index\n kernel.launch @llm.experts.prepare_half_{mode}_{width}[{shape.replace('index','%M',1).replace('index','%G',1)}]({args}):[{shape}]({types})\n"
            text.append(prep.scenario(name, buffers, inputs, outputs, command))
    return "\n".join(text)


if __name__ == "__main__":
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    Path(sys.argv[-1]).write_text(emit() + emit_group64(paths))
