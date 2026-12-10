#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Dense sink prefill using the maintained independent F64 attention anchors."""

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


def emit(reference, helpers, rodata, destination, mode="first"):
    ref = load(reference, "sink_prefill_reference")
    paths = {Path(p).name: p for p in helpers}
    h = load(paths["fixtures.py"], "sink_prefill_emitter")
    raw = load(rodata, "sink_prefill_rodata")
    rows, capacity, pool, base, count = 32, 128, 256, 63, 32
    width, kh, group, window = 128, 4, 8, 0
    if mode == "h64":
        width, kh, base = 64, 8, 0
    elif mode == "h128_window_partial":
        capacity, pool, base, count, window = 640, 704, 512, 17, 513
    elif mode == "zero":
        count = 0
    elif mode == "short":
        width, kh, base, count = 64, 8, 0, 1
    elif mode == "h64_window_partial":
        width, kh, capacity, pool, base, count, window = 64, 8, 256, 384, 127, 17, 128
    heads, qwidth = kh * group, kh * group * width
    stride, ko = 2 * kh * width, 64
    vo = ko + pool * stride
    co, mo, qo, oo, so = 12, 4, 12, 8, 16
    scale = ref.f32(1 / math.sqrt(width))
    if count < rows:
        oo = 0
    mapping = (
        (2, 0) if mode == "first" else tuple(reversed(range((capacity + 63) // 64)))
    )
    sinks = tuple((-80.0, -3.0, 0.0, 1.5, 80.0)[head % 5] for head in range(heads))
    query, expected = [], []
    for row in range(rows):
        if row >= count:
            query.extend([math.nan] * qwidth)
            expected.extend([0.0] * qwidth)
            continue
        qscale = ref.f32(1 + (row % 5) / 8 + 2**-17)
        query.extend(
            ref.f32(ref.query(head, lane) * qscale)
            for head in range(heads)
            for lane in range(width)
        )
        values, _, _ = ref.anchors(
            base + row + 1,
            kh,
            gqa=group,
            maximum_parts=1,
            head_size=width,
            window=window,
            sink_mode=1,
            sink_values=sinks,
            score_scale=scale,
            query_scale=qscale,
        )
        expected.extend(values)
    cachebytes = vo + pool * stride + 64
    cache = bytearray(struct.pack("<e", math.nan) * (cachebytes // 2))
    cache[:ko] = struct.pack("<e", -77.0) * (ko // 2)
    cache[-64:] = struct.pack("<e", -77.0) * 32
    for token in range(base + count):
        physical = mapping[token // 64] * 64 + token % 64
        for head in range(kh):
            for lane in range(width):
                key = ref.key(token, head, lane)
                value = ref.common_value(token, head) + (lane % 7) / 32
                # The existing dyadic reference is exact for staged F16 keys
                # and values in this bounded consumer case.
                assert struct.unpack("<e", struct.pack("<e", key))[0] == key
                assert struct.unpack("<e", struct.pack("<e", value))[0] == value
                delta = physical * stride + 2 * (head * width + lane)
                struct.pack_into("<e", cache, ko + delta, key)
                struct.pack_into("<e", cache, vo + delta, value)
    pack = lambda code, values: struct.pack("<" + code * len(values), *values)
    payloads = {
        "control": ("i32", pack("i", [-77] * 3 + [count, base, 0, 0, 0] + [-77] * 2)),
        "map": ("i32", pack("i", [-77, *mapping, -77])),
        "query": ("f32", pack("f", [-77.0] * (qo // 4) + query + [-77.0] * 3)),
        # The maintained emitter's guards use four-byte units. Cache operands
        # therefore expose raw i32 words while the operation reads F16 K/V.
        "cache": ("i32", bytes(cache)),
        "sinks": ("f32", pack("f", [-77.0] * (so // 4) + list(sinks) + [-77.0] * 4)),
        "output": (
            "f32",
            pack(
                "f",
                [-991.0] * (oo // 4)
                + expected
                + [-991.0] * (2 if count == rows else 0),
            ),
        ),
    }
    if mode == "zero_grid":
        for key in ("query", "sinks"):
            typ, data = payloads[key]
            payloads[key] = (typ, pack("f", [math.nan] * (len(data) // 4)))
        typ, data = payloads["output"]
        payloads["output"] = (typ, pack("f", [-991.0] * (len(data) // 4)))
    args = list(payloads)
    out = h.Emit()
    out.add(
        f"kernel.decl @llm.attention.attend_sink_h{width}(%R:index,%QH:index) launch(%R:index,%QH:index,%KH:index,%C:index,%W:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%so:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:buffer,%output:buffer)"
    )
    out.add(
        f"kernel.decl @llm.platform.attention.flash_prefill_h{width}_gqa8_sink_window_bulk(%R:index,%launch_kh:index) launch(%R:index,%KH:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%so:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:buffer,%output:buffer,%W:index)"
    )
    for key, (_, data) in payloads.items():
        raw.blob_initializer(out, "sink_prefill_" + mode + "_" + key, [(0, data)])
    out.add(
        "template.decl @llm.attention.decode_sink_rows(%H:index,%R:index,%QH:index,%KH:index,%C:index,%W:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:view<[%QH]xf32>,%output:buffer)"
    )
    for arm in (
        ("native", "candidate")
        if mode == "zero_grid"
        else ("native", "candidate", "selected")
    ):
        name = f"sink_prefill_h{width}_{mode}_" + arm
        if count < rows:
            name += f"_c{rows}_a{count}"
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(f"  func.call @sink_prefill_{mode}_{key}(%{key}) : (buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @sink_prefill_{mode}_output(%output) : (buffer)")
        out.end()
        body = ""
        for key, value, typ in (
            ("R", rows, "index"),
            ("QH", heads, "index"),
            ("KH", kh, "index"),
            ("C", capacity, "index"),
            ("P", pool, "index"),
            ("W", window, "index"),
            ("stride", stride, "offset"),
            ("ko", ko, "offset"),
            ("vo", vo, "offset"),
            ("mo", mo, "offset"),
            ("co", co, "offset"),
            ("qo", qo, "offset"),
            ("oo", oo, "offset"),
            ("so", so, "offset"),
        ):
            body += f"  %{key} = index.constant {value} : {typ}\n"
        body += f"  %scale = scalar.constant {scale!r} : f32\n"
        if arm == "native":
            body += f"  kernel.launch @llm.attention.attend_sink_h{width}[%R,%QH](%R,%QH,%KH,%C,%W,%P,%scale,%stride,%ko,%vo,%mo,%co,%qo,%oo,%so,%control,%map,%query,%cache,%sinks,%output) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)"
        elif arm == "candidate":
            body += f"  kernel.launch @llm.platform.attention.flash_prefill_h{width}_gqa8_sink_window_bulk[%R,%KH](%R,%KH,%C,%P,%scale,%stride,%ko,%vo,%mo,%co,%qo,%oo,%so,%control,%map,%query,%cache,%sinks,%output,%W) : [index,index](index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer,index)"
        else:
            body += f"  %H = index.constant {width} : index\n"
            body += (
                "  %sink_view = buffer.view %sinks[%so] : buffer -> view<[%QH]xf32>\n"
            )
            body += "  template.apply<@llm.attention.decode_sink_rows>(%H,%R,%QH,%KH,%C,%W,%P,%scale,%stride,%ko,%vo,%mo,%co,%qo,%oo,%control,%map,%query,%cache,%sink_view,%output) : (index,index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,view<[%QH]xf32>,buffer)"
        if mode == "zero_grid":
            body = "  %zero = index.constant 0 : index\n" + body
            body = body.replace(
                "attend_sink_h128[%R,%QH]", "attend_sink_h128[%zero,%QH]"
            )
            body = body.replace(
                "sink_window_bulk[%R,%KH]", "sink_window_bulk[%R,%zero]"
            )
        out.command(name + ".actual", args, body)
        tensors = [
            (key, len(data) // 4, typ, -991.0 if typ == "f32" else -77)
            for key, (typ, data) in payloads.items()
        ]
        out.scenario(
            name,
            tensors,
            args,
            approx={} if mode == "zero_grid" else {"output": (1e-5, 0.0)},
        )
        if mode in ("first", "h64"):
            out.add(f"check.benchmark<@{name}> @bench_sink_h{width}_{arm}")
            if arm == "native":
                out.add(f"check.benchmark<@{name}> @bench_sink_h{width}_native_control")
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    # Match existing h512 fixture loading without ambient PYTHONPATH changes.
    reference = sys.argv[1]
    helpers = sys.argv[2:4]
    paths = {Path(p).name: p for p in helpers}
    emit(
        reference,
        helpers,
        paths["real_weight_fixtures.py"],
        sys.argv[4],
        sys.argv[5] if len(sys.argv) > 5 else "first",
    )
