#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent staged-F32 H256/H512 oracles, frozen before device execution.

Uses the maintained scenario/rodata emitter; expectations never read device data.
"""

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


def packed(values, kind="f"):
    return struct.pack("<" + kind * len(values), *values)


def rms(h, values, gamma, epsilon):
    squares = [h.F(x * x) for x in values]
    total = h.F(math.fsum(squares))
    mean = h.F(total / len(values))
    inverse = h.F(1 / math.sqrt(h.F(mean + epsilon)))
    return [h.F(h.F(x * inverse) * g) for x, g in zip(values, gamma)]


def rotary(h, values, pairs, step, position):
    # Explicitly staged: F32(pair*step), correctly rounded F32 exp, then
    # F32(position*frequency). Ideal-F64 angles are not this reference.
    H = len(values)
    half = H // 2
    out = list(values)
    for pair in range(pairs):
        frequency = h.F(math.exp(h.F(h.F(pair) * step)))
        angle = h.F(h.F(position) * frequency)
        sine = h.F(math.sin(angle))
        cosine = h.F(math.cos(angle))
        a, b = values[pair], values[pair + half]
        out[pair] = h.F(h.F(a * cosine) - h.F(b * sine))
        out[pair + half] = h.F(h.F(b * cosine) + h.F(a * sine))
    return out


def copy(h, raw, out, symbol, data):
    raw.blob_initializer(out, symbol, [(0, data)])


def prepare(h, raw, destination, H, C):
    assert H in (128, 256, 512) and C in (1, 17, 512)
    heads = 2
    context = 262144
    epsilon = h.F(1e-6)
    step = h.F(-2 * math.log(h.F(1e6 if H == 512 else 1e4)) / H)
    args = ["control", "input", "gamma", "output"]
    o = h.Emit()
    o.add(
        f"kernel.decl @llm.attention.prepare_qk_padded_h{H}(%C:index,%heads:index) launch(%C:index,%heads:index,%capacity:index,%pairs:index,%step:f32,%epsilon:f32,%co:offset,%io:offset,%oo:offset,%control:buffer,%input:buffer,%gamma:buffer,%output:buffer)"
    )
    cases = (
        [(1, p, 0) for p in (0, 1, 63, 64, 1023, 1024, 262143, -1, 262144)]
        if C == 1
        else [(a, 63, 0) for a in (0, 9, 17, -1, 18)] + [(17, 262136, 0)]
    )
    if C == 512:
        cases = [(512, 63, 0)]
    for A, position, _ in cases:
        for mode in ((0,) if C == 512 else (0, 1, 2)):
            pairs = 64 if H == 512 else H // 2
            if mode == 2:
                pairs = 0 if H == 128 else max(1, pairs // 2)
            valid = (
                max(0, min(A, C, context - position))
                if 0 <= A <= C and 0 <= position < context
                else 0
            )
            name = f'prepare_h{H}_c{C}_a{valid}_count{A if A>=0 else "negative"}_pos{position if position>=0 else "negative"}_m{mode}'
            gamma = [h.F(0.5 + (i % 7) * 0.125) if i % 31 else 0.0 for i in range(H)]
            inputs = []
            expected = []
            for row in range(C):
                for head in range(heads):
                    values = [
                        h.F(((i * 5 + row * 3 + head * 7) % 17 - 8) * 0.125)
                        for i in range(H)
                    ]
                    if mode == 1:
                        values[: H // 2] = [0.0] * (H // 2)
                    if row >= valid:
                        values = [float("nan")] * H
                    inputs += values
                    expected += (
                        rotary(
                            h,
                            rms(h, values, gamma, epsilon),
                            pairs,
                            step,
                            position + row,
                        )
                        if row < valid
                        else [0.0] * H
                    )
            for key, data in {
                "control": packed([A, position, 31, 37, 41], "i"),
                "input": packed(inputs),
                "gamma": packed(gamma),
            }.items():
                copy(h, raw, o, name + ".init_" + key, data)
            copy(h, raw, o, name + ".expected_output", packed(expected))
            o.func(name + ".init", args)
            for key in ["control", "input", "gamma"]:
                o.add(f"  func.call @{name}.init_{key}(%{key}) : (buffer)")
            o.end()
            o.func(name + ".expected", args)
            o.add(f"  func.call @{name}.expected_output(%output) : (buffer)")
            o.end()
            o.command(
                name + ".actual",
                args,
                f"""  %C = index.constant {C} : index
  %heads = index.constant {heads} : index
  %capacity = index.constant {context} : index
  %pairs = index.constant {pairs} : index
  %step = scalar.constant {step} : f32
  %epsilon = scalar.constant {epsilon} : f32
  %origin = index.constant 0 : offset
  kernel.launch @llm.attention.prepare_qk_padded_h{H}[%C,%heads](%C,%heads,%capacity,%pairs,%step,%epsilon,%origin,%origin,%origin,%control,%input,%gamma,%output) : [index,index](index,index,index,index,f32,f32,offset,offset,offset,buffer,buffer,buffer,buffer)""",
            )
            tensors = [
                ("control", 5, "i32", 99),
                ("input", C * heads * H, "f32", "0.0"),
                ("gamma", H, "f32", "0.0"),
                ("output", C * heads * H, "f32", "99.0"),
            ]
            o.scenario(
                name,
                tensors,
                args,
                approx={"output": (2e-5, 2e-5)},
                repeat=3 if C == 17 else 1,
            )
    Path(destination).write_text("".join(o.lines))


PROFILES = (
    (256, 16, 8, 2048, 1024),
    (512, 16, 1, 2048, 0),
    (512, 16, 2, 2048, 0),
    (256, 32, 16, 4096, 1024),
    (512, 32, 4, 4096, 0),
    (256, 8, 2, 1024, 512),
    (512, 8, 2, 1024, 0),
    (256, 8, 1, 512, 512),
    (512, 8, 1, 512, 0),
)


def attention(h, raw, destination, profile, C, sink_mode=False, sink_head=128):
    H, QH, KH, M, window = (
        (
            (
                64,
                64 if profile < 2 else 8,
                8 if profile < 2 else 1,
                512,
                128 if profile % 2 else 0,
            )
            if sink_head == 64
            else (128, 32, 4, 512, 513 if profile else 0)
        )
        if sink_mode
        else PROFILES[profile]
    )
    P = capacity = 1088
    pages = 17
    stride = 2 * M
    ko = 64
    vo = ko + P * stride
    cachebytes = vo + P * stride + 16
    args = ["control", "query", "cache", "map", "output"]
    o = h.Emit()
    o.add(
        "func.decl @h512.fixture_cache(%H:index,%KH:index,%M:index,%P:index,%pages:index,%position:index,%paged:i1,%cache:buffer,%map:buffer)"
    )
    if not sink_mode:
        o.add(
            f"kernel.decl @llm.attention.attend_padded_h{H}(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
    if sink_mode:
        args += ["sinks"]
        o.add(
            f"kernel.decl @llm.attention.attend_sink_h{H}(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%pool:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%so:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:buffer,%output:buffer)"
        )
    scale = h.F(1 / math.sqrt(H)) if sink_mode else 1.0
    sink_values = [(-16.0, 0.0, 4.0, 64.0)[head % 4] for head in range(QH)]
    cases = (
        [
            (1, p)
            for p in (
                (
                    (0, 1, 127, 128, 129, 511, 512, -1, 1088)
                    if sink_head == 64
                    else (0, 63, 64, 511, 512, 513, 514, -1, 1088)
                )
                if sink_mode
                else (0, 1, 63, 64, 1023, 1024, 1025, -1, 1088)
            )
        ]
        if C == 1
        else [(a, 63) for a in (0, 9, 17, -1, 18)] + [(17, 1080)]
    )
    if not sink_mode and profile >= 5 and window:
        cases += (
            [(1, p) for p in (window - 1, window, window + 1)]
            if C == 1
            else [(C, window - C // 2)]
        )
    for A, position in cases:
        valid = (
            max(0, min(A, C, capacity - position))
            if 0 <= A <= C and 0 <= position < capacity
            else 0
        )
        for paged in (False, True):
            name = f'{"sink" if sink_mode else "attention"}_g{profile}_c{C}_a{valid}_count{A if A>=0 else "negative"}_p{position if position>=0 else "negative"}_paged{int(paged)}'
            query = [0.0] * (C * QH * H)
            expected = [0.0] * (C * QH * H)
            for row in range(C):
                for head in range(QH):
                    q = (
                        0.0
                        if sink_mode and head % 4 == 1
                        else h.F(0.25 * (1 + (head + row) % 3))
                    )
                    query[(row * QH + head) * H + H - 1] = (
                        q if row < valid else float("nan")
                    )
                    if row >= valid:
                        continue
                    kh = head // (QH // KH)
                    pos = position + row
                    start = max(0, pos - window + 1) if window else 0
                    # Scalar F64 softmax over independently stated fixed F16
                    # inputs. No production traversal/reduction helper is read.
                    keys = [
                        h.H((token % 7 - 3) / 16 + kh / 32)
                        for token in range(start, pos + 1)
                    ]
                    scores = [h.F(h.F(q * key) * scale) for key in keys]
                    maximum = max([*scores, sink_values[head]] if sink_mode else scores)
                    weights = [math.exp(score - maximum) for score in scores]
                    total = math.fsum(weights) + (
                        math.exp(sink_values[head] - maximum) if sink_mode else 0
                    )
                    components = []
                    for lane in range(11):
                        values = [
                            h.H(
                                (
                                    1000.0
                                    if token > position
                                    else 32.0 if token == 0 else 2.0
                                )
                                + (token % 13) / 32
                                + kh / 4
                                + lane / 16
                            )
                            for token in range(start, pos + 1)
                        ]
                        components.append(
                            h.F(
                                math.fsum(w * v for w, v in zip(weights, values))
                                / total
                            )
                        )
                    for lane in range(H):
                        expected[(row * QH + head) * H + lane] = components[lane % 11]
            copy(h, raw, o, name + ".init_query", packed(query))
            copy(h, raw, o, name + ".expected_output", packed(expected))
            if sink_mode:
                copy(
                    h,
                    raw,
                    o,
                    name + ".init_sinks",
                    packed(
                        [99.0] * 4
                        + (sink_values if valid else [float("nan")] * QH)
                        + [99.0] * 4
                    ),
                )
            o.func(name + ".init", args)
            o.add(f"  func.call @{name}.init_query(%query) : (buffer)")
            if sink_mode:
                o.add(f"  func.call @{name}.init_sinks(%sinks) : (buffer)")
            o.view("control", 5, "i32")
            for j, value in enumerate([A, position, 31, 37, 41]):
                o.put("control", j, value, 5, "i32")
            o.add(
                f"""  %H = index.constant {H} : index
  %KH = index.constant {KH} : index
  %M = index.constant {M} : index
  %P = index.constant {P} : index
  %pages = index.constant {pages} : index
  %position = index.constant {max(position,0)} : index
  %paged = scalar.constant {str(paged).lower()} : i1
  func.call @h512.fixture_cache(%H,%KH,%M,%P,%pages,%position,%paged,%cache,%map) : (index,index,index,index,index,index,i1,buffer,buffer)"""
            )
            o.end()
            o.func(name + ".expected", args)
            o.add(f"  func.call @{name}.expected_output(%output) : (buffer)")
            o.end()
            body = f"""  %C = index.constant {C} : index
  %QH = index.constant {QH} : index
  %KH = index.constant {KH} : index
  %capacity = index.constant {capacity} : index
  %window = index.constant {window} : index
  %pool = index.constant {P if paged else 0} : index
  %stride = index.constant {stride} : offset
  %ko = index.constant {ko} : offset
  %vo = index.constant {vo} : offset
  %origin = index.constant 0 : offset
  kernel.launch @llm.attention.attend_padded_h{H}[%C,%QH](%C,%QH,%KH,%capacity,%window,%pool,%stride,%ko,%vo,%origin,%origin,%origin,%origin,%control,%map,%query,%cache,%output) : [index,index](index,index,index,index,index,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"""
            if sink_mode:
                before, _ = body.split("  kernel.launch", 1)
                body = (
                    before
                    + f"  %scale = scalar.constant {scale} : f32\n  %so = index.constant 16 : offset\n  kernel.launch @llm.attention.attend_sink_h{H}[%C,%QH](%C,%QH,%KH,%capacity,%window,%pool,%scale,%stride,%ko,%vo,%origin,%origin,%origin,%origin,%so,%control,%map,%query,%cache,%sinks,%output) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)"
                )
            o.command(name + ".actual", args, body)
            fill = struct.unpack("<i", struct.pack("<2e", -777.0, -777.0))[0]
            tensors = [
                ("control", 5, "i32", 99),
                ("query", C * QH * H, "f32", "0.0"),
                ("cache", cachebytes // 4, "i32", fill),
                ("map", pages, "i32", 99),
                ("output", C * QH * H, "f32", "99.0"),
            ]
            if sink_mode:
                tensors.append(("sinks", QH + 8, "f32", "99.0"))
            o.scenario(
                name,
                tensors,
                args,
                approx={"output": (2e-5, 2e-5)},
                repeat=3 if C == 17 else 1,
            )
    Path(destination).write_text("".join(o.lines))


def sink_lifecycle(h, raw, destination, window):
    """Actual H64 cache publication -> attention -> append -> dirty reset."""
    C, QH, KH, H, P = 17, 8, 1, 64, 192
    stride, ko, vo = 128, 64, 64 + P * 128
    cachebytes = vo + P * 128 + 16
    sinks = [-16.0, 0.0, 4.0, 64.0] * 2
    args = [
        "control",
        "map",
        "key",
        "prefill",
        "append",
        "reset",
        "query",
        "sinks",
        "cache",
        "initial_out",
        "append_out",
        "reset_out",
    ]
    out = h.Emit()
    out.add("""kernel.def @sink.fixture_control() {
  %one=index.constant 1:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%active:i32,%position:i32,%control:buffer) {
  %origin=index.constant 0:offset
  %view=buffer.view %control[%origin]:buffer -> view<5xi32>
  view.store %active,%view[0]:i32,view<5xi32>
  view.store %position,%view[1]:i32,view<5xi32>
  kernel.return
}""")
    out.add(
        "kernel.decl @llm.decoder.publish_kv_h64(%C:index,%KH:index) launch(%layer:index,%layers:index,%capacity:index,%pool:index,%base:offset,%co:offset,%mo:offset,%control:buffer,%map:buffer,%key:buffer,%value:buffer,%cache:buffer)"
    )
    out.add(
        "kernel.decl @llm.attention.attend_sink_h64(%C:index,%QH:index) launch(%C:index,%QH:index,%KH:index,%capacity:index,%window:index,%pool:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%so:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:buffer,%output:buffer)"
    )
    name = f"sink_h64_lifecycle_w{window}"
    values = [[h.H(1 + row / 8 + lane / 128) for lane in range(H)] for row in range(C)]
    append = [h.H(10 + lane / 128) for lane in range(H)]
    reset = [h.H(-7 + lane / 128) for lane in range(H)]
    expected_initial = []
    for row in range(C):
        start = max(0, row - window + 1) if window else 0
        for head in range(QH):
            expected_initial += [
                h.F(
                    math.fsum(values[i][lane] for i in range(start, row + 1))
                    / (row - start + 1 + math.exp(sinks[head]))
                )
                for lane in range(H)
            ]
    expected_append = []
    expected_reset = []
    for head in range(QH):
        expected_append += [
            h.F(
                (math.fsum(v[lane] for v in values) + append[lane])
                / (C + 1 + math.exp(sinks[head]))
            )
            for lane in range(H)
        ]
        expected_reset += [
            h.F(reset[lane] / (1 + math.exp(sinks[head]))) for lane in range(H)
        ]
    expected_append += [0.0] * ((C - 1) * QH * H)
    expected_reset += [0.0] * ((C - 1) * QH * H)
    init = {
        "prefill": packed([v for row in values for v in row]),
        "append": packed(append + [0.0] * ((C - 1) * H)),
        "reset": packed(reset + [0.0] * ((C - 1) * H)),
        "sinks": packed(sinks),
    }
    for key, data in init.items():
        copy(h, raw, out, name + ".init_" + key, data)
    for key, data in (
        ("initial_out", expected_initial),
        ("append_out", expected_append),
        ("reset_out", expected_reset),
    ):
        copy(h, raw, out, name + ".expected_" + key, packed(data))
    final_cache = bytearray(struct.pack("<2e", -777, -777) * (cachebytes // 4))
    for row in range(C + 1):
        for lane in range(H):
            struct.pack_into("<e", final_cache, ko + row * stride + lane * 2, 0.0)
            struct.pack_into(
                "<e",
                final_cache,
                vo + row * stride + lane * 2,
                (
                    reset[lane]
                    if row == 0
                    else append[lane] if row == C else values[row][lane]
                ),
            )
    copy(h, raw, out, name + ".expected_cache", bytes(final_cache))
    for stage, active, position in (
        ("initial", C, 0),
        ("append", 1, C),
        ("reset", 1, 0),
    ):
        out.func(name + ".control_" + stage, ["control"])
        out.view("control", 5, "i32")
        for j, value in enumerate((active, position, 31, 37, 41)):
            out.put("control", j, value, 5, "i32")
        out.end()
    out.func(name + ".init", args)
    out.add(f"  func.call @{name}.control_initial(%control):(buffer)")
    for key in init:
        out.add(f"  func.call @{name}.init_{key}(%{key}):(buffer)")
    out.end()
    out.func(name + ".expected", args)
    for key in ("initial_out", "append_out", "reset_out", "cache"):
        out.add(f"  func.call @{name}.expected_{key}(%{key}):(buffer)")
    out.add(f"  func.call @{name}.control_reset(%control):(buffer)")
    out.end()
    body = f"""  %C=index.constant {C}:index
  %QH=index.constant {QH}:index
  %KH=index.constant {KH}:index
  %capacity=index.constant {P}:index
  %window=index.constant {window}:index
  %pool=index.constant 0:index
  %layer=index.constant 0:index
  %layers=index.constant 1:index
  %origin=index.constant 0:offset
  %stride=index.constant {stride}:offset
  %ko=index.constant {ko}:offset
  %vo=index.constant {vo}:offset
  %scale=scalar.constant 0.125:f32
"""
    for stage, value, key in (
        ("initial", "prefill", "initial_out"),
        ("append", "append", "append_out"),
        ("reset", "reset", "reset_out"),
    ):
        active, position = (
            (C, 0) if stage == "initial" else (1, C) if stage == "append" else (1, 0)
        )
        body += f"  %active_{stage}=scalar.constant {active}:i32\n  %position_{stage}=scalar.constant {position}:i32\n  kernel.launch @sink.fixture_control[](%active_{stage},%position_{stage},%control):[](i32,i32,buffer)\n"
        body += f"  kernel.launch @llm.decoder.publish_kv_h64[%C,%KH](%layer,%layers,%capacity,%pool,%ko,%origin,%origin,%control,%map,%key,%{value},%cache):[index,index](index,index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
        body += f"  kernel.launch @llm.attention.attend_sink_h64[%C,%QH](%C,%QH,%KH,%capacity,%window,%pool,%scale,%stride,%ko,%vo,%origin,%origin,%origin,%origin,%origin,%control,%map,%query,%cache,%sinks,%{key}):[index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
    out.command(name + ".actual", args, body)
    fill = struct.unpack("<i", struct.pack("<2e", -777, -777))[0]
    tensors = [
        ("control", 5, "i32", 99),
        ("map", 3, "i32", 99),
        ("key", C * KH * H, "f32", 0.0),
        ("prefill", C * KH * H, "f32", 0.0),
        ("append", C * KH * H, "f32", 0.0),
        ("reset", C * KH * H, "f32", 0.0),
        ("query", C * QH * H, "f32", 0.5),
        ("sinks", QH, "f32", 0.0),
        ("cache", cachebytes // 4, "i32", fill),
    ] + [
        (key, C * QH * H, "f32", 99.0)
        for key in ("initial_out", "append_out", "reset_out")
    ]
    out.scenario(
        name,
        tensors,
        args,
        approx={
            key: (2e-5, 2e-5) for key in ("initial_out", "append_out", "reset_out")
        },
        repeat=3,
    )
    Path(destination).write_text("".join(out.lines))


def publication(h, raw, destination, profile, C):
    H, QH, KH, M, window = PROFILES[profile]
    P = capacity = 128
    pages = 2
    stride = 2 * M
    ko = 64
    vo = ko + P * stride
    cachebytes = vo + P * stride + 16
    args = ["control", "key", "value", "cache", "map", "normal"]
    o = h.Emit()
    o.add(
        f"kernel.decl @h512.observe_vnorm_h{H}(%C:index,%heads:index) launch(%C:index,%heads:index,%capacity:index,%epsilon:f32,%control:buffer,%value:buffer,%normal:buffer)"
    )
    o.add(
        f"kernel.decl @llm.attention.publish_kv_padded_h{H}(%C:index,%heads:index) launch(%C:index,%heads:index,%capacity:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%io:offset,%epsilon:f32,%control:buffer,%map:buffer,%key:buffer,%value:buffer,%cache:buffer)"
    )
    cases = (
        [(1, p) for p in (0, 63, 64, -1, 128)]
        if C == 1
        else [(a, 63) for a in (0, 9, 17, -1, 18)] + [(17, 120)]
    )
    for A, position in cases:
        valid = (
            max(0, min(A, C, capacity - position))
            if 0 <= A <= C and 0 <= position < capacity
            else 0
        )
        for mode in (0, 1):
            epsilon = h.F(1e-6 if mode == 0 else 0.125)
            name = f'publication_g{profile}_c{C}_a{valid}_count{A if A>=0 else "negative"}_p{position if position>=0 else "negative"}_m{mode}'
            keys = []
            values = []
            normal = []
            chunks = []
            for row in range(C):
                kr = []
                vr = []
                nr = []
                for head in range(KH):
                    amp = (0.5, 1.0, 1.5, 2.0)[(head + row) % 4]
                    rawv = [
                        amp * (-1 if (lane + head + row) % 3 else 1)
                        for lane in range(H)
                    ]
                    expected = rms(h, rawv, [1.0] * H, epsilon)
                    # Exact F16 publication is intentionally kept away from
                    # Vnorm rounding boundaries; prepared-K independently
                    # supplies explicit F16 midpoint and signed-zero anchors.
                    for value in expected:
                        frac = (abs(value) * 2048) % 1
                        assert abs(frac - 0.5) / 2048 > 2e-5 + 2e-5 * abs(value)
                    rawk = [
                        h.F(
                            (
                                1 + 2**-11,
                                1 + 2**-11 + 2**-20,
                                1 + 2**-11 - 2**-20,
                                -1 - 2**-11,
                                2**-24,
                                2**-25,
                                0.0,
                                -0.0,
                            )[(lane + head) % 8]
                        )
                        for lane in range(H)
                    ]
                    kr += rawk if row < valid else [float("nan")] * H
                    vr += rawv if row < valid else [float("nan")] * H
                    nr += expected if row < valid else [0.0] * H
                keys += kr
                values += vr
                normal += nr
                if row < valid:
                    logical = position + row
                    physical = ((logical // 64 + 1) % pages) * 64 + logical % 64
                    chunks += [
                        (ko + physical * stride, packed(kr, "e")),
                        (vo + physical * stride, packed(nr, "e")),
                    ]
            for key, data in {
                "key": packed(keys),
                "value": packed(values),
                "control": packed([A, position, 31, 37, 41], "i"),
                "map": packed([1, 0], "i"),
            }.items():
                copy(h, raw, o, name + ".init_" + key, data)
            raw.blob_initializer(o, name + ".expected_cache", chunks)
            copy(h, raw, o, name + ".expected_normal", packed(normal))
            o.func(name + ".init", args)
            for key in ["key", "value", "control", "map"]:
                o.add(f"  func.call @{name}.init_{key}(%{key}) : (buffer)")
            o.end()
            o.func(name + ".expected", args)
            o.add(f"  func.call @{name}.expected_cache(%cache) : (buffer)")
            o.add(f"  func.call @{name}.expected_normal(%normal) : (buffer)")
            o.end()
            o.command(
                name + ".actual",
                args,
                f"""  %C = index.constant {C} : index
  %heads = index.constant {KH} : index
  %capacity = index.constant {capacity} : index
  %pool = index.constant {P} : index
  %stride = index.constant {stride} : offset
  %ko = index.constant {ko} : offset
  %vo = index.constant {vo} : offset
  %origin = index.constant 0 : offset
  %eps = scalar.constant {epsilon} : f32
  kernel.launch @h512.observe_vnorm_h{H}[%C,%heads](%C,%heads,%capacity,%eps,%control,%value,%normal) : [index,index](index,index,index,f32,buffer,buffer,buffer)
  kernel.launch @llm.attention.publish_kv_padded_h{H}[%C,%heads](%C,%heads,%capacity,%pool,%stride,%ko,%vo,%origin,%origin,%origin,%eps,%control,%map,%key,%value,%cache) : [index,index](index,index,index,index,offset,offset,offset,offset,offset,offset,f32,buffer,buffer,buffer,buffer,buffer)""",
            )
            fill = struct.unpack("<i", struct.pack("<2e", -777.0, -777.0))[0]
            tensors = [
                ("control", 5, "i32", 99),
                ("key", C * KH * H, "f32", "0.0"),
                ("value", C * KH * H, "f32", "0.0"),
                ("cache", cachebytes // 4, "i32", fill),
                ("map", pages, "i32", 99),
                ("normal", C * KH * H, "f32", "99.0"),
            ]
            o.scenario(
                name,
                tensors,
                args,
                approx={"normal": (2e-5, 2e-5)},
                repeat=3 if C == 17 else 1,
            )
    Path(destination).write_text("".join(o.lines))


def main():
    paths = sys.argv[1:3]
    destination, kind, H, C = sys.argv[3:]
    paths = {Path(p).name: p for p in paths}
    h = load(paths["fixtures.py"], "base_h512_helpers")
    raw = load(paths["real_weight_fixtures.py"], "base_h512_rodata")
    if kind == "prepare":
        prepare(h, raw, destination, int(H), int(C))
    elif kind == "attention":
        attention(h, raw, destination, int(H), int(C))
    elif kind == "sink":
        attention(h, raw, destination, int(H), int(C), sink_mode=True)
    elif kind == "sink64":
        attention(h, raw, destination, int(H), int(C), sink_mode=True, sink_head=64)
    elif kind == "sink_lifecycle":
        sink_lifecycle(h, raw, destination, int(H))
    elif kind == "publication":
        publication(h, raw, destination, int(H), int(C))
    else:
        raise ValueError(kind)


if __name__ == "__main__":
    main()
