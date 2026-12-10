#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent separate RMS, rank64 projections and gain/forget order."""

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


def packed(values, fmt="f"):
    return struct.pack("<" + fmt * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "controller_helpers")
    raw = load(paths["real_weight_fixtures.py"], "controller_raw")
    out = h.Emit()
    out.add(
        """kernel.decl @llm.inkling2.controller_prepare(%T:index) launch(%T:index,%count:buffer,%input:buffer,%message:buffer,%output:buffer)
kernel.decl @llm.inkling2.controller_project(%T:index,%K:index,%N:index) launch(%T:index,%K:index,%N:index,%count:buffer,%input:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.inkling2.controller_finish(%T:index) launch(%T:index,%count:buffer,%input:buffer,%message:buffer,%gain:buffer,%forget:buffer,%output:buffer)"""
    )
    T, E, R = 4, 2304, 64
    down = [h.F(((k + 3 * r) % 17 - 8) / 1024) for r in range(R) for k in range(2 * E)]
    gain = [h.F(((k * 3 + r) % 11 - 5) / 64) for r in range(E) for k in range(R)]
    forget = [h.F(((k * 7 + r * 2) % 13 - 6) / 128) for r in range(E) for k in range(R)]
    for active in (3, 0):
        name = f"controller_c{T}_a{active}"
        factors = [0.125, 2**-20, 65536.0, 1]
        x = [
            h.F((c % 11 - 5) * factors[r]) if r < active else math.nan
            for r in range(T)
            for c in range(E)
        ]
        m = [
            h.F((c % 7 - 3) * factors[r] * 16) if r < active else math.nan
            for r in range(T)
            for c in range(E)
        ]
        expected = []
        for row in range(T):
            if row >= active:
                expected.extend([0.0] * E)
                continue
            concatenated = []
            for values in (x[row * E : (row + 1) * E], m[row * E : (row + 1) * E]):
                energy = h.F(math.fsum(v * v for v in values))
                inverse = h.F(1 / math.sqrt(h.F(h.F(energy / E) + h.F(1e-6))))
                concatenated.extend(h.F(v * inverse) for v in values)
            z = [
                h.F(
                    math.fsum(
                        concatenated[k] * down[r * 2 * E + k] for k in range(2 * E)
                    )
                )
                for r in range(R)
            ]
            for c in range(E):
                g0 = h.F(math.fsum(z[k] * gain[c * R + k] for k in range(R)))
                f0 = h.F(math.fsum(z[k] * forget[c * R + k] for k in range(R)))
                g, f = h.F(math.tanh(g0)), h.F(math.tanh(f0))
                retained = h.F(x[row * E + c] - h.F(f * x[row * E + c]))
                expected.append(h.F(retained + h.F(g * m[row * E + c])))
        data = {
            "count": packed([active, 0, 0], "i"),
            "input": packed(x),
            "message": packed(m),
            "down": packed(down),
            "gain": packed(gain),
            "forget": packed(forget),
            "reference": packed(expected),
        }
        for key, blob in data.items():
            raw.blob_initializer(out, name + "." + key, [(0, blob)])
        args = ["count", "input", "message", "down", "gain", "forget", "output"]
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %T=index.constant {T}:index
  %E=index.constant {E}:index
  %K=index.constant {2*E}:index
  %R=index.constant {R}:index
  %prepared_bytes=index.constant {T*2*E*4}:offset
  %rank_bytes=index.constant {T*R*4}:offset
  %hidden_bytes=index.constant {T*E*4}:offset
  %prepared=buffer.alloca<global> align(256) %prepared_bytes:buffer
  %z=buffer.alloca<global> align(256) %rank_bytes:buffer
  %g=buffer.alloca<global> align(256) %hidden_bytes:buffer
  %f=buffer.alloca<global> align(256) %hidden_bytes:buffer
  kernel.launch @llm.inkling2.controller_prepare[%T](%T,%count,%input,%message,%prepared):[index](index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_project[%T,%K,%R](%T,%K,%R,%count,%prepared,%down,%z):[index,index,index](index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_project[%T,%R,%E](%T,%R,%E,%count,%z,%gain,%g):[index,index,index](index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_project[%T,%R,%E](%T,%R,%E,%count,%z,%forget,%f):[index,index,index](index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_finish[%T](%T,%count,%input,%message,%g,%f,%output):[index](index,buffer,buffer,buffer,buffer,buffer,buffer)""",
        )
        out.scenario(
            name,
            [(key, len(data[key]), "i8", 99) for key in args[:-1]]
            + [("output", T * E, "f32", -13.0)],
            ["output"],
            approx={"output": (1e-5, 1e-4)},
        )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
