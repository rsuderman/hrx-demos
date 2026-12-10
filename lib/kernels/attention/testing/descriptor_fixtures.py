#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Finite common-descriptor contracts and actual nongated scalar-core consumers."""

import importlib.util
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(helper, raw, destination):
    out = helper.Emit()
    out.add(
        "func.decl @llm.attention.descriptor_position(%row:index,%rows:index,%capacity:index,%origin:offset,%control:buffer)  ->  (i1,index)"
    )
    out.add(
        "func.decl pure @llm.attention.descriptor_geometry(%rows:index,%qh:index,%kh:index,%h:index,%capacity:index,%pool:index,%stride:offset,%window:index,%gate:i1,%sink:i1)  ->  (i1)"
    )
    out.add(
        "func.decl pure @llm.attention.descriptor_cache_plane_bytes(%capacity:index,%pool:index,%stride:offset)  ->  (offset)"
    )
    out.add(
        "func.decl pure @llm.attention.descriptor_cache_geometry(%rows:index,%qh:index,%kh:index,%h:index,%cap:index,%pool:index,%stride:offset) -> (i1)"
    )
    out.add("func.decl pure @llm.attention.descriptor_no_gate(%value:f32)  ->  (f32)")

    def subject(name, args, body):
        out.add(
            f"kernel.def @{name}.kernel() {{\n %one=index.constant 1:index\n kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one):index\n}} launch("
            + ",".join("%" + a + ":buffer" for a in args)
            + ") {\n"
            + body
            + "\n kernel.return\n}"
        )
        out.command(
            name + ".actual",
            args,
            " kernel.launch @"
            + name
            + ".kernel("
            + ",".join("%" + a for a in args)
            + "):("
            + ",".join("buffer" for _ in args)
            + ")",
        )

    def expected(name, values, args=None):
        out.func(name + ".expected", args or ["output"])
        out.view("output", len(values), "i32")
        for i, value in enumerate(values):
            out.put("output", i, value, len(values), "i32")
        out.end()

    packets = [
        (1, 1, 64, 0, 1),
        (1, 1, 64, 0, 0),
        (1, 0, 64, 0, 0),
        (1, -1, 64, 0, 0),
        (1, 2, 64, 0, 0),
        (1, 1, 64, -1, 0),
        (1, 1, 64, 64, 0),
        (1, 1, 64, 63, 0),
        (128, 128, 512, 500, 11),
        (128, 128, 512, 500, 12),
        (128, 129, 512, 0, 0),
        (128, 65, 512, 256, 64),
        (128, 65, 512, 256, 65),
    ]
    for co in [0, 12]:
        for i, (rows, n, cap, base, row) in enumerate(packets):
            name = f"descriptor_packet_o{co}_{i}"
            words = co // 4 + 2
            out.func(name + ".init", ["control", "output"])
            out.view("control", words, "i32")
            out.put("control", co // 4, n, words, "i32")
            out.put("control", co // 4 + 1, base, words, "i32")
            out.end()
            valid = 0 < n <= rows and 0 <= row < n and base >= 0 and base + row < cap
            expected(
                name, [int(valid), base + row if valid else 0], ["control", "output"]
            )
            subject(
                name,
                ["control", "output"],
                f""" %row=index.constant {row}:index
 %rows=index.constant {rows}:index
 %cap=index.constant {cap}:index
 %co=index.constant {co}:offset
 %zero=index.constant 0:index
 %v,%p=func.call @llm.attention.descriptor_position(%row,%rows,%cap,%co,%control):(index,index,index,offset,buffer) -> (i1,index)
 %flag=scalar.extui %v:i1 to i32
 %position=scf.select %v,%p,%zero:index
 %p32=index.cast %position:index to i32
 %o=index.constant 0:offset
 %result=buffer.view %output[%o]:buffer -> view<2xi32>
 view.store %flag,%result[0]:i32,view<2xi32>
 view.store %p32,%result[1]:i32,view<2xi32>""",
            )
            out.scenario(
                name,
                [("control", words, "i32", 99), ("output", 2, "i32", 99)],
                ["output"],
            )

    base = [1, 14, 2, 64, 64, 0, 256, 0, False, False]
    cases = [
        base,
        [1, 24, 8, 128, 131072, 4194304, 2064, 0, False, False],
        [128, 24, 8, 128, 512, 512, 2048, 0, False, False],
    ]
    for field, value in [
        (0, 0),
        (0, 513),
        (1, 0),
        (1, 129),
        (2, 0),
        (2, 3),
        (3, 256),
        (4, 0),
        (4, 262145),
        (5, 63),
        (5, 4194368),
        (6, 255),
        (6, 254),
        (6, 2147483650),
        (7, 1),
        (8, True),
        (9, True),
    ]:
        c = base.copy()
        c[field] = value
        cases.append(c)
    c = base.copy()
    c[6] = 2147483648
    cases.append(c)
    for i, case in enumerate(cases):
        rows, qh, kh, h, cap, pool, stride, window, gate, sink = case
        name = f"descriptor_geometry_{i}"
        valid = (
            1 <= rows <= 512
            and 1 <= qh <= 128
            and 1 <= kh <= 128
            and qh % kh == 0
            and h in [64, 128]
            and 1 <= cap <= 262144
            and 0 <= pool <= 4194304
            and pool % 64 == 0
            and kh * h * 2 <= stride <= 2147483648
            and stride % 2 == 0
            and window == 0
            and not gate
            and not sink
        )
        cache_valid = valid or (case[:7] == base[:7])
        expected(name, [int(valid), int(cache_valid)])
        body = ""
        for key, value, typ in zip(
            [
                "rows",
                "qh",
                "kh",
                "h",
                "cap",
                "pool",
                "stride",
                "window",
                "gate",
                "sink",
            ],
            case,
            ["index"] * 6 + ["offset", "index", "i1", "i1"],
        ):
            op = "scalar" if typ == "i1" else "index"
            literal = str(value).lower() if typ == "i1" else str(value)
            body += f" %{key}={op}.constant {literal}:{typ}\n"
        body += """ %valid=func.call pure @llm.attention.descriptor_geometry(%rows,%qh,%kh,%h,%cap,%pool,%stride,%window,%gate,%sink):(index,index,index,index,index,index,offset,index,i1,i1) -> (i1)
 %cache=func.call pure @llm.attention.descriptor_cache_geometry(%rows,%qh,%kh,%h,%cap,%pool,%stride):(index,index,index,index,index,index,offset) -> (i1)
 %cache_flag=scalar.extui %cache:i1 to i32
 %flag=scalar.extui %valid:i1 to i32
 %o=index.constant 0:offset
 %result=buffer.view %output[%o]:buffer -> view<2xi32>
 view.store %flag,%result[0]:i32,view<2xi32>
 view.store %cache_flag,%result[1]:i32,view<2xi32>"""
        subject(name, ["output"], body)
        out.scenario(name, [("output", 2, "i32", 99)], ["output"], init=False)

    for i, (cap, pool, stride) in enumerate([(64, 0, 256), (64, 128, 272)]):
        name = f"descriptor_plane_{i}"
        expected(name, [(pool or cap) * stride])
        subject(
            name,
            ["output"],
            f""" %cap=index.constant {cap}:index
 %pool=index.constant {pool}:index
 %stride=index.constant {stride}:offset
 %bytes=func.call pure @llm.attention.descriptor_cache_plane_bytes(%cap,%pool,%stride):(index,index,offset) -> (offset)
 %b=index.cast %bytes:offset to i32
 %o=index.constant 0:offset
 %result=buffer.view %output[%o]:buffer -> view<1xi32>
 view.store %b,%result[0]:i32,view<1xi32>""",
        )
        out.scenario(name, [("output", 1, "i32", 99)], ["output"], init=False)
    for i, bits in enumerate(
        [0, -2147483648, 1065353216, -8388609, 2139095040, -8388608, 2143289345]
    ):
        name = f"descriptor_identity_{i}"
        expected(name, [bits])
        subject(
            name,
            ["output"],
            f""" %bits=scalar.constant {bits}:i32
 %value=scalar.bitcast %bits:i32 to f32
 %same=func.call pure @llm.attention.descriptor_no_gate(%value):(f32) -> (f32)
 %back=scalar.bitcast %same:f32 to i32
 %o=index.constant 0:offset
 %result=buffer.view %output[%o]:buffer -> view<1xi32>
 view.store %back,%result[0]:i32,view<1xi32>""",
        )
        out.scenario(name, [("output", 1, "i32", 99)], ["output"], init=False)

    # Actual maintained scalar core: two equal-score keys yield their mean.
    # Each case retains independent origins, padded cache stride and output guards.
    out.add(
        "template.decl @llm.attention.row_padded_window_f32(%qh:index,%kh:index,%h:index,%qw:index,%kw:index,%stride:offset,%capacity:index,%window:index,%pool:index,%mo:offset,%qo:offset,%oo:offset,%ko:offset,%vo:offset,%map:buffer,%scale:f32,%position:i32,%head:index,%lane:index,%gate:i1,%query:buffer,%unused_gate:buffer,%key:buffer,%value:buffer,%output:buffer)"
    )
    for h, qh, kh in [(64, 14, 2), (128, 24, 8)]:
        for paged, n in [(False, 1), (True, 1), (True, 0)]:
            name = f"descriptor_core_h{h}_p{int(paged)}_n{n}"
            pool = 128 if paged else 0
            cap = 64
            stride = kh * h * 2 + 16
            physical = pool or cap
            plane = physical * stride
            ko = 16
            vo = ko + plane + 64
            qo = 16
            oo = 32
            co = 12
            mo = 4
            cache = bytearray(vo + plane + 16)
            for t in range(2):
                row = (64 if paged else 0) + t
                for k in range(kh):
                    for d in range(h):
                        struct.pack_into(
                            "<e",
                            cache,
                            vo + row * stride + 2 * (k * h + d),
                            1 + 2 * t + k / 8 + d / 256,
                        )
            args = ["control", "map", "query", "cache", "output"]
            sizes = [
                ("control", 5, "i32", 99),
                ("map", 2, "i32", 99),
                ("query", qo // 4 + qh * h, "f32", 99.0),
                ("cache", len(cache) // 4, "i32", 99),
                ("output", oo // 4 + qh * h + 4, "f32", 99.0),
            ]
            raw.blob_initializer(out, name + ".cache", [(0, cache)])
            out.func(name + ".init", args)
            out.add(f" func.call @{name}.cache(%cache):(buffer)")
            out.view("control", 5, "i32")
            out.put("control", 3, n, 5, "i32")
            out.put("control", 4, 1, 5, "i32")
            out.view("map", 2, "i32")
            out.put("map", 1, int(paged), 2, "i32")
            out.zero("query", qo // 4 + qh * h)
            out.end()
            gold = [
                (2 + (head // (qh // kh)) / 8 + d / 256) if n else 0.0
                for head in range(qh)
                for d in range(h)
            ]
            raw.blob_initializer(
                out, name + ".gold", [(oo, struct.pack("<" + "f" * len(gold), *gold))]
            )
            out.func(name + ".expected", args)
            out.add(f" func.call @{name}.gold(%output):(buffer)")
            out.end()
            body = ""
            for key, value, typ in [
                ("rows", 1, "index"),
                ("qh", qh, "index"),
                ("kh", kh, "index"),
                ("h", h, "index"),
                ("qw", qh * h, "index"),
                ("kw", kh * h, "index"),
                ("cap", cap, "index"),
                ("window", 0, "index"),
                ("pool", pool, "index"),
                ("stride", stride, "offset"),
                ("co", co, "offset"),
                ("mo", mo, "offset"),
                ("qo", qo, "offset"),
                ("oo", oo, "offset"),
                ("ko", ko, "offset"),
                ("vo", vo, "offset"),
                ("z", 0, "index"),
            ]:
                body += f" %{key}=index.constant {value}:{typ}\n"
            body += """ %no=scalar.constant false:i1
 %scale=scalar.constant 0.125:f32
 %head=kernel.workgroup.id<x>:index
 %lane=kernel.workitem.id<x>:index
 %valid,%position=func.call @llm.attention.descriptor_position(%z,%rows,%cap,%co,%control):(index,index,index,offset,buffer) -> (i1,index)
 scf.if %valid {
  %p32=index.cast %position:index to i32
  template.apply<@llm.attention.row_padded_window_f32>(%qh,%kh,%h,%qw,%kw,%stride,%cap,%window,%pool,%mo,%qo,%oo,%ko,%vo,%map,%scale,%p32,%head,%lane,%no,%query,%query,%cache,%cache,%output):(index,index,index,index,index,offset,index,index,index,offset,offset,offset,offset,offset,buffer,f32,i32,index,index,i1,buffer,buffer,buffer,buffer,buffer)
 } else {
  %start=index.mul %head,%h:index
  %element=index.add %start,%lane:index
  %zero=scalar.constant 0.0:f32
  %out=buffer.view %output[%oo]:buffer -> view<[%qw]xf32>
  view.store %zero,%out[%element]:f32,view<[%qw]xf32>
 }"""
            out.add(
                f"kernel.def @{name}.kernel() {{\n %qh=index.constant {qh}:index\n %h=index.constant {h}:index\n %one=index.constant 1:index\n kernel.launch.config workgroups(%qh,%one,%one) workgroup_size(%h,%one,%one):index\n}} launch("
                + ",".join("%" + a + ":buffer" for a in args)
                + ") {\n"
                + body
                + "\n kernel.return\n}"
            )
            out.command(
                name + ".actual",
                args,
                " kernel.launch @"
                + name
                + ".kernel("
                + ",".join("%" + a for a in args)
                + "):(buffer,buffer,buffer,buffer,buffer)",
            )
            out.scenario(name, sizes, ["output"], approx={"output": (3e-6, 1e-5)})
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    files = {Path(p).name: p for p in sys.argv[1:-1]}
    emit(
        load(files["fixtures.py"], "helper"),
        load(files["real_weight_fixtures.py"], "raw"),
        sys.argv[-1],
    )
