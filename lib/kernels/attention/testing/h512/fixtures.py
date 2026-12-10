#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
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
    (256, 24, 3, 1024, 1024),
    (512, 24, 3, 2048, 0),
)


def emit_grouped_cache_reference(out, name, H, KH, M, P, pages):
    """Freeze finite row patterns, then copy whole occupied rows in the VM."""
    # All terms are exact binary fractions in F32. Packing performs the only
    # required rounding, to F16. A compact bank avoids cloning full cache
    # images into each VM oracle module and keeps padding sentinels untouched.
    zeros = bytes(2 * (H - 1))
    keys = b"".join(
        zeros + struct.pack("<e", (token_mod - 3) / 16 + head / 32)
        for token_mod in range(7)
        for head in range(KH)
    )
    values = b"".join(
        packed(
            [
                base + token_mod / 32 + head / 4 + (lane % 11) / 16
                for head in range(KH)
                for lane in range(H)
            ],
            kind="e",
        )
        for base in (32, 2, 1000)
        for token_mod in range(13)
    )
    # Local symbols avoid conflicting banks when the six fixtures are merged.
    for suffix, data in (("keys", keys), ("values", values)):
        out.add(f'global.rodata.def @{name}.{suffix} = bytes("{data.hex()}")')
    out.add(
        f"""func.def @{name}(%rows: buffer, %pages_data: buffer, %cache: buffer, %map: buffer) {{
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %count = index.constant {P} : index
  %stride = index.constant {2*M} : offset
  %used = index.constant {2*H*KH} : offset
  %map_size = index.constant {4*pages} : offset
  %ko = index.constant 64 : offset
  %vo = index.constant {64+2*M*P} : offset
  %keys = global.load @{name}.keys : buffer
  %values = global.load @{name}.values : buffer
  %index = buffer.view %rows[%origin] : buffer -> view<{P}x2xi32>
  buffer.copy %pages_data[%origin], %map[%origin], %map_size
  scf.for %token = [%zero to %count step %one] {{
    %key_id = view.load %index[%token,0] : view<{P}x2xi32> -> i32
    %value_id = view.load %index[%token,1] : view<{P}x2xi32> -> i32
    %ki = index.cast %key_id : i32 to index
    %vi = index.cast %value_id : i32 to index
    %key_source = index.scale %ki, %used : index, offset -> offset
    %value_source = index.scale %vi, %used : index, offset -> offset
    %row = index.scale %token, %stride : index, offset -> offset
    %key_target = index.add %ko, %row : offset
    %value_target = index.add %vo, %row : offset
    buffer.copy %keys[%key_source], %cache[%key_target], %used
    buffer.copy %values[%value_source], %cache[%value_target], %used
  }}
  func.return
}}"""
    )
    return name


def emit_cache_indices(out, name, P, pages, position, paged):
    page_map = [(page + 1) % pages if paged else page for page in range(pages)]
    row_indices = []
    for physical in range(P):
        page, lane = divmod(physical, 64)
        logical = ((page - 1) % pages * 64 + lane) if paged else physical
        kind = 2 if logical > position else 0 if logical == 0 else 1
        row_indices.extend((logical % 7, kind * 13 + logical % 13))
    for suffix, values in (("rows", row_indices), ("pages", page_map)):
        data = packed(values, kind="i")
        out.add(f'global.rodata.def @{name}.{suffix} = bytes("{data.hex()}")')


def attention(
    h,
    raw,
    destination,
    profile,
    C,
    sink_mode=False,
    sink_head=128,
    visible_keys=None,
    split_compare=False,
    shifted=False,
    edges=False,
):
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
    assert H * KH <= M, (H, KH, M)
    if visible_keys is not None:
        assert not sink_mode and H == 512 and C == 128
        assert visible_keys in (511, 512, 513, 1024, 2048)
    P = capacity = 4096 if visible_keys is not None else 1088
    pages = P // 64
    stride = 2 * M
    ko = 64
    vo = ko + P * stride
    cachebytes = vo + P * stride + 16
    args = ["control", "query", "cache", "map", "output"]
    o = h.Emit()
    gpu_cache = not sink_mode and visible_keys is None
    references = {}
    if gpu_cache:
        o.add(
            "kernel.decl @h512.fixture_cache_gpu(%P:index,%KH:index,%H:index) launch(%H:index,%KH:index,%M:index,%P:index,%pages:index,%position:index,%paged:i1,%cache:buffer,%map:buffer)"
        )
        cache_reference = emit_grouped_cache_reference(
            o, f"grouped.cache_reference.g{profile}.c{C}", H, KH, M, P, pages
        )
    else:
        o.add(
            "func.decl @h512.fixture_cache(%H:index,%KH:index,%M:index,%P:index,%pages:index,%position:index,%paged:i1,%cache:buffer,%map:buffer)"
        )
    if shifted:
        o.add(
            "func.decl @h512.fixture_shifted_cache(%visible:index,%H:index,%KH:index,%M:index,%P:index,%pages:index,%position:index,%paged:i1,%cache:buffer,%map:buffer)"
        )
    if split_compare:
        o.add(
            "template.decl @llm.attention.padded_split_h512(%C:index,%H:index,%QH:index,%KH:index,%M:index,%capacity:index,%pool:index,%map_count:index,%cache_bytes:index,%key_origin:index,%value_origin:index,%control:view<5xi32>,%map:view<[%map_count]xi32>,%query:view<[%C]x[%QH]x[%H]xf32>,%cache:view<[%cache_bytes]xi8>,%output:view<[%C]x[%QH]x[%H]xf32>)"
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
    if visible_keys is not None:
        # Match the actual model's baked capacity and launched rows. These
        # values change the visible prefix, not the allocation geometry.
        cases = [(1, visible_keys - 1)]
    if edges:
        cases = [(0, 2047), (-1, 2047), (129, 2047), (1, -1), (1, 4096), (2, 2047)]
    # Window boundaries can coincide with the standard page/history cases.
    for A, position in dict.fromkeys(cases):
        valid = (
            max(0, min(A, C, capacity - position))
            if 0 <= A <= C and 0 <= position < capacity
            else 0
        )
        for paged, split in (
            (p, s)
            for p in (False, True)
            for s in ((False, True) if split_compare else (False,))
        ):
            name = f'{"sink" if sink_mode else "attention"}_g{profile}_c{C}_a{valid}_count{A if A>=0 else "negative"}_p{position if position>=0 else "negative"}_paged{int(paged)}'
            name += ("_shifted" if shifted else "") + ("_split" if split else "")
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
                        h.H(
                            (token % 7 - 3) / 16
                            + kh / 32
                            + (
                                8 * (token // (visible_keys // 4)) - 12
                                if shifted
                                else 0
                            )
                        )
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
                                + (8 * (token // (visible_keys // 4)) if shifted else 0)
                            )
                            for token in range(start, pos + 1)
                        ]
                        components.append(
                            h.F(
                                math.fsum(w * v for w, v in zip(weights, values))
                                / total
                            )
                        )
                        if shifted and lane == 0:
                            # Independent mutation witnesses: an otherwise correct
                            # merge must not hide missing/wrong partial maxima.
                            width = visible_keys // 4
                            states = []
                            for part in range(4):
                                ps = scores[part * width : (part + 1) * width]
                                pv = values[part * width : (part + 1) * width]
                                pm = max(ps)
                                pw = [math.exp(s - pm) for s in ps]
                                states.append(
                                    (
                                        pm,
                                        math.fsum(pw),
                                        math.fsum(w * v for w, v in zip(pw, pv)),
                                    )
                                )
                            wrong_equal = math.fsum(s[2] for s in states) / math.fsum(
                                s[1] for s in states
                            )
                            reversed_weights = [
                                math.exp(s[0] - maximum) for s in reversed(states)
                            ]
                            wrong_wired = math.fsum(
                                w * s[2] for w, s in zip(reversed_weights, states)
                            ) / math.fsum(
                                w * s[1] for w, s in zip(reversed_weights, states)
                            )
                            bound = 2e-5 + 2e-5 * abs(components[-1])
                            assert abs(wrong_equal - components[-1]) > bound
                            assert abs(wrong_wired - components[-1]) > bound
                    for lane in range(H):
                        expected[(row * QH + head) * H + lane] = components[lane % 11]
            # Decode witnesses retain full guarded C128 storage and assertions;
            # only the active row needs a constant initializer payload.
            initialized = valid * QH * H if visible_keys is not None else len(query)
            copy(h, raw, o, name + ".init_query", packed(query[:initialized]))
            copy(h, raw, o, name + ".expected_output", packed(expected[:initialized]))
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
            if gpu_cache:
                cache_key = (max(position, 0), paged)
                if cache_key not in references:
                    reference = f"{cache_reference}.samples{len(references)}"
                    references[cache_key] = reference
                    emit_cache_indices(o, reference, P, pages, *cache_key)
                reference = references[cache_key]
            o.func(name + ".init", args)
            o.add(f"  func.call @{name}.init_query(%query) : (buffer)")
            if sink_mode:
                o.add(f"  func.call @{name}.init_sinks(%sinks) : (buffer)")
            o.view("control", 5, "i32")
            for j, value in enumerate([A, position, 31, 37, 41]):
                o.put("control", j, value, 5, "i32")
            if not gpu_cache:
                cache_init = (
                    "h512.fixture_shifted_cache" if shifted else "h512.fixture_cache"
                )
                extra = (
                    f"  %visible = index.constant {visible_keys} : index\n"
                    if shifted
                    else ""
                )
                o.add(
                    f"""  %H = index.constant {H} : index
  %KH = index.constant {KH} : index
  %M = index.constant {M} : index
  %P = index.constant {P} : index
  %pages = index.constant {pages} : index
  %position = index.constant {max(position,0)} : index
  %paged = scalar.constant {str(paged).lower()} : i1
{extra}  func.call @{cache_init}({"%visible," if shifted else ""}%H,%KH,%M,%P,%pages,%position,%paged,%cache,%map) : ({"index," if shifted else ""}index,index,index,index,index,index,i1,buffer,buffer)"""
                )
            o.end()
            o.func(name + ".expected", args)
            if gpu_cache:
                o.add(
                    f"""  %reference_rows = global.load @{reference}.rows : buffer
  %reference_pages = global.load @{reference}.pages : buffer
  func.call @{cache_reference}(%reference_rows,%reference_pages,%cache,%map) : (buffer,buffer,buffer,buffer)"""
                )
            if visible_keys is not None:
                o.zero("output", C * QH * H)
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
            if split:
                before, _ = body.split("  kernel.launch", 1)
                body = (
                    before
                    + f"""  %H = index.constant {H} : index
  %M = index.constant {M} : index
  %pages = index.constant {pages} : index
  %bytes = index.constant {cachebytes} : index
  %ki = index.constant {ko} : index
  %vi = index.constant {vo} : index
  %cv = buffer.view %control[%origin] : buffer -> view<5xi32>
  %mv = buffer.view %map[%origin] : buffer -> view<{pages}xi32>
  %qv = buffer.view %query[%origin] : buffer -> view<{C}x{QH}x{H}xf32>
  %cachev = buffer.view %cache[%origin] : buffer -> view<{cachebytes}xi8>
  %ov = buffer.view %output[%origin] : buffer -> view<{C}x{QH}x{H}xf32>
  template.apply<@llm.attention.padded_split_h512>(%C,%H,%QH,%KH,%M,%capacity,%pool,%pages,%bytes,%ki,%vi,%cv,%mv,%qv,%cachev,%ov) : (index,index,index,index,index,index,index,index,index,index,index,view<5xi32>,view<{pages}xi32>,view<{C}x{QH}x{H}xf32>,view<{cachebytes}xi8>,view<{C}x{QH}x{H}xf32>)"""
                )
            if sink_mode:
                before, _ = body.split("  kernel.launch", 1)
                body = (
                    before
                    + f"  %scale = scalar.constant {scale} : f32\n  %so = index.constant 16 : offset\n  kernel.launch @llm.attention.attend_sink_h{H}[%C,%QH](%C,%QH,%KH,%capacity,%window,%pool,%scale,%stride,%ko,%vo,%origin,%origin,%origin,%origin,%so,%control,%map,%query,%cache,%sinks,%output) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)"
                )
            if gpu_cache:
                body = f"""  %fixture_H = index.constant {H} : index
  %fixture_KH = index.constant {KH} : index
  %fixture_M = index.constant {M} : index
  %fixture_P = index.constant {P} : index
  %fixture_pages = index.constant {pages} : index
  %fixture_position = index.constant {max(position,0)} : index
  %fixture_paged = scalar.constant {str(paged).lower()} : i1
  kernel.launch @h512.fixture_cache_gpu[%fixture_P,%fixture_KH,%fixture_H](%fixture_H,%fixture_KH,%fixture_M,%fixture_P,%fixture_pages,%fixture_position,%fixture_paged,%cache,%map) : [index,index,index](index,index,index,index,index,index,i1,buffer,buffer)
""" + body
            o.command(name + ".actual", args, body)
            fill = struct.unpack("<i", struct.pack("<2e", -777.0, -777.0))[0]
            tensors = [
                ("control", 5, "i32", 99),
                ("query", C * QH * H, "f32", "99.0" if visible_keys else "0.0"),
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
            if visible_keys is not None:
                o.add(f"check.benchmark<@{name}> @bench_{name}")
                o.add(f"check.benchmark<@{name}> @bench_{name}_control")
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


def split_replay(h, raw, destination):
    """Reuse actual provider scratch/output across changing eligibility and Q."""
    C, QH, KH, H, M, P = 128, 16, 2, 512, 2048, 4096
    assert H * KH <= M, (H, KH, M)
    words, partial_words = C * QH * H, QH * 4 * (H + 2)
    zero_flags = 4 * C * QH
    flags_words = zero_flags + 2 * partial_words
    stride, ko = M * 2, 64
    vo = ko + P * stride
    cachebytes = vo + P * stride + 16
    args = [
        "control",
        "query",
        "cache",
        "map",
        "parts",
        "saved_parts",
        "flags",
        "output",
        "first",
        "fallback",
        "invalid",
    ]
    o = h.Emit()
    o.add(
        "func.decl @h512.fixture_cache(%H:index,%KH:index,%M:index,%P:index,%pages:index,%position:index,%paged:i1,%cache:buffer,%map:buffer)"
    )
    o.add(
        "kernel.decl @llm.attention.attend_padded_split4_h512(%C:index,%heads:index) launch(%C:index,%heads:index,%kh:index,%capacity:index,%window:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%partials:buffer,%output:buffer)"
    )
    o.add(
        "kernel.decl @llm.attention.merge_padded_split4_h512(%heads:index) launch(%C:index,%heads:index,%capacity:index,%window:index,%co:offset,%oo:offset,%control:buffer,%partials:buffer,%output:buffer)"
    )
    o.add(f"""kernel.def @h512.replay_control() {{
  %one=index.constant 1:index
  %heads=index.constant 16:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%heads,%one,%one):index
}} launch(%count:i32,%position:i32,%q:f32,%control:buffer,%query:buffer) {{
  %origin=index.constant 0:offset
  %zero=index.constant 0:index
  %lane=kernel.workitem.id<x>:index
  %head=index.assume %lane [range(%lane,0,15)]:index
  %cv=buffer.view %control[%origin]:buffer -> view<5xi32>
  %qv=buffer.view %query[%origin]:buffer -> view<16x512xf32>
  view.store %q,%qv[%head,511]:f32,view<16x512xf32>
  %leader=index.cmp eq,%head,%zero:index
  scf.if %leader {{
    view.store %count,%cv[0]:i32,view<5xi32>
    view.store %position,%cv[1]:i32,view<5xi32>
  }}
  kernel.return
}}
kernel.def @h512.replay_copy(%words:index) {{
  %step=index.constant 256:index
  %tail=index.constant 255:index
  %padded=index.add %words,%tail:index
  %groups=index.div %padded,%step:index
  %one=index.constant 1:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%step,%one,%one):index
}} launch(%words:index,%source:buffer,%target:buffer) {{
  %group=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %step=index.constant 256:index
  %base=index.mul %group,%step:index
  %i=index.add %base,%lane:index
  %valid=index.cmp ult,%i,%words:index
  scf.if %valid {{
    %origin=index.constant 0:offset
    %src=buffer.view %source[%origin]:buffer -> view<[%words]xf32>
    %dst=buffer.view %target[%origin]:buffer -> view<[%words]xf32>
    %v=view.load %src[%i]:view<[%words]xf32> -> f32
    view.store %v,%dst[%i]:f32,view<[%words]xf32>
  }}
  kernel.return
}}
kernel.def @h512.replay_zeros() {{
  %heads=index.constant 16:index
  %rows=index.constant 128:index
  %threads=index.constant 512:index
  %one=index.constant 1:index
  kernel.launch.config workgroups(%heads,%rows,%one) workgroup_size(%threads,%one,%one):index
}} launch(%active:index,%offset:index,%output:buffer,%flags:buffer) {{
  %row=kernel.workgroup.id<y>:index
  %head=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %heads=index.constant 16:index
  %width=index.constant 512:index
  %r=index.mul %row,%heads:index
  %slot=index.add %r,%head:index
  %base=index.mul %slot,%width:index
  %i=index.add %base,%lane:index
  %origin=index.constant 0:offset
  %zero=index.constant 0:index
  %zi=scalar.constant 0:i32
  %one=scalar.constant 1:i32
  %inactive=index.cmp uge,%row,%active:index
  %bad=scf.if %inactive -> (i32) {{
    %out=buffer.view %output[%origin]:buffer -> view<{words}xi32>
    %bits=view.load %out[%i]:view<{words}xi32> -> i32
    %same=scalar.cmpi eq,%bits,%zi:i32
    %flag=scf.select %same,%zi,%one:i32
    scf.yield %flag:i32
  }} else {{
    scf.yield %zi:i32
  }}
  %sum=kernel.workgroup.reduce<addi> %bad:i32
  %leader=index.cmp eq,%lane,%zero:index
  scf.if %leader {{
    %at=index.add %offset,%slot:index
    %fv=buffer.view %flags[%origin]:buffer -> view<{flags_words}xi32>
    view.store %sum,%fv[%at]:i32,view<{flags_words}xi32>
  }}
  kernel.return
}}
kernel.def @h512.replay_preserved() {{
  %groups=index.constant {(partial_words+255)//256}:index
  %threads=index.constant 256:index
  %one=index.constant 1:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%offset:index,%saved:buffer,%current:buffer,%flags:buffer) {{
  %g=kernel.workgroup.id<x>:index
  %l=kernel.workitem.id<x>:index
  %step=index.constant 256:index
  %base=index.mul %g,%step:index
  %i=index.add %base,%l:index
  %words=index.constant {partial_words}:index
  %valid=index.cmp ult,%i,%words:index
  scf.if %valid {{
    %origin=index.constant 0:offset
    %a=buffer.view %saved[%origin]:buffer -> view<{partial_words}xi32>
    %b=buffer.view %current[%origin]:buffer -> view<{partial_words}xi32>
    %f=buffer.view %flags[%origin]:buffer -> view<{flags_words}xi32>
    %av=view.load %a[%i]:view<{partial_words}xi32> -> i32
    %bv=view.load %b[%i]:view<{partial_words}xi32> -> i32
    %same=scalar.cmpi eq,%av,%bv:i32
    %zero=scalar.constant 0:i32
    %one=scalar.constant 1:i32
    %flag=scf.select %same,%zero,%one:i32
    %at=index.add %offset,%i:index
    view.store %flag,%f[%at]:i32,view<{flags_words}xi32>
  }}
  kernel.return
}}""")

    def reference(visible, q):
        output, partials = [], []
        for head in range(QH):
            kh = head // (QH // KH)
            keys = [h.H((token % 7 - 3) / 16 + kh / 32) for token in range(visible)]
            scores = [h.F(q * key) for key in keys]
            values = [
                [
                    h.H(
                        (32 if token == 0 else 2)
                        + (token % 13) / 32
                        + kh / 4
                        + lane / 16
                    )
                    for token in range(visible)
                ]
                for lane in range(11)
            ]
            maximum = max(scores)
            weights = [math.exp(score - maximum) for score in scores]
            denominator = math.fsum(weights)
            components = [
                h.F(math.fsum(w * v for w, v in zip(weights, lane)) / denominator)
                for lane in values
            ]
            output.extend(components[lane % 11] for lane in range(H))
            for part in range(4):
                begin, end = visible * part // 4, visible * (part + 1) // 4
                pm = max(scores[begin:end])
                pw = [math.exp(score - pm) for score in scores[begin:end]]
                numerators = [
                    h.F(math.fsum(w * v for w, v in zip(pw, lane[begin:end])))
                    for lane in values
                ]
                partials.extend(numerators[lane % 11] for lane in range(H))
                partials.extend([h.F(pm), h.F(math.fsum(pw))])
        return output, partials

    first, saved = reference(2048, 0.25)
    fallback, _ = reference(128, 0.5)
    last, parts = reference(1024, 0.75)
    name = "split_replay"
    for suffix, values in [
        ("first", first),
        ("fallback", fallback),
        ("last", last),
        ("saved", saved),
        ("parts", parts),
        ("query", [0.0] * (QH * H)),
    ]:
        copy(h, raw, o, name + "." + suffix, packed(values))
    o.func(name + ".init", args)
    o.add(f"  func.call @{name}.query(%query) : (buffer)")
    o.view("control", 5, "i32")
    for at, value in enumerate((1, 2047, 31, 37, 41)):
        o.put("control", at, value, 5, "i32")
    o.add(
        f"""  %H=index.constant {H}:index
  %KH=index.constant {KH}:index
  %M=index.constant {M}:index
  %P=index.constant {P}:index
  %pages=index.constant 64:index
  %position=index.constant 4095:index
  %paged=scalar.constant true:i1
  func.call @h512.fixture_cache(%H,%KH,%M,%P,%pages,%position,%paged,%cache,%map):(index,index,index,index,index,index,i1,buffer,buffer)"""
    )
    o.end()
    o.func(name + ".expected", args)
    o.view("control", 5, "i32")
    o.put("control", 0, 1, 5, "i32")
    o.put("control", 1, 1023, 5, "i32")
    o.add(f"  func.call @{name}.query(%query) : (buffer)")
    o.view("query", words)
    for head in range(QH):
        o.put("query", head * H + H - 1, 0.75, words)
    for key, suffix in [
        ("output", "last"),
        ("first", "first"),
        ("fallback", "fallback"),
    ]:
        o.zero(key, words)
        o.add(f"  func.call @{name}.{suffix}(%{key}) : (buffer)")
    o.zero("invalid", words)
    o.zero("flags", flags_words, "i32")
    o.add(
        f"  func.call @{name}.saved(%saved_parts) : (buffer)\n  func.call @{name}.parts(%parts) : (buffer)"
    )
    o.end()
    body = f"""  %C=index.constant {C}:index
  %heads=index.constant {QH}:index
  %kh=index.constant {KH}:index
  %capacity=index.constant {P}:index
  %pool=index.constant {P}:index
  %window=index.constant 0:index
  %stride=index.constant {stride}:offset
  %ko=index.constant {ko}:offset
  %vo=index.constant {vo}:offset
  %origin=index.constant 0:offset
  %words=index.constant {words}:index
  %part_words=index.constant {partial_words}:index
  %zero=index.constant 0:index
  %scratch_first=index.constant {zero_flags}:index
  %scratch_second=index.constant {zero_flags+partial_words}:index
"""
    for ordinal, (stage, count, position, q) in enumerate(
        [
            ("first", 1, 2047, 0.25),
            ("fallback", 1, 127, 0.5),
            ("invalid", 0, 2047, 0.5),
            ("last", 1, 1023, 0.75),
        ]
    ):
        body += f"""  %{stage}_count=scalar.constant {count}:i32
  %{stage}_position=scalar.constant {position}:i32
  %{stage}_q=scalar.constant {q}:f32
  kernel.launch @h512.replay_control(%{stage}_count,%{stage}_position,%{stage}_q,%control,%query):(i32,i32,f32,buffer,buffer)
  kernel.launch @llm.attention.attend_padded_split4_h512[%C,%heads](%C,%heads,%kh,%capacity,%window,%pool,%stride,%ko,%vo,%origin,%origin,%origin,%origin,%control,%map,%query,%cache,%parts,%output):[index,index](index,index,index,index,index,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llm.attention.merge_padded_split4_h512[%heads](%C,%heads,%capacity,%window,%origin,%origin,%control,%parts,%output):[index](index,index,index,index,offset,offset,buffer,buffer,buffer)
"""
        body += f"  %{stage}_active=index.constant {count}:index\n  %{stage}_zero_offset=index.constant {ordinal*C*QH}:index\n  kernel.launch @h512.replay_zeros(%{stage}_active,%{stage}_zero_offset,%output,%flags):(index,index,buffer,buffer)\n"
        if stage != "last":
            body += f"  kernel.launch @h512.replay_copy[%words](%words,%output,%{stage}):[index](index,buffer,buffer)\n"
        if stage == "first":
            body += "  kernel.launch @h512.replay_copy[%part_words](%part_words,%parts,%saved_parts):[index](index,buffer,buffer)\n"
        if stage in ("fallback", "invalid"):
            offset = "%scratch_first" if stage == "fallback" else "%scratch_second"
            body += f"  kernel.launch @h512.replay_preserved({offset},%saved_parts,%parts,%flags):(index,buffer,buffer,buffer)\n"
    o.command(name + ".actual", args, body)
    fill = struct.unpack("<i", struct.pack("<2e", -777.0, -777.0))[0]
    tensors = [
        ("control", 5, "i32", 99),
        ("query", words, "f32", "99.0"),
        ("cache", cachebytes // 4, "i32", fill),
        ("map", 64, "i32", 99),
        ("parts", partial_words, "f32", "99.0"),
        ("saved_parts", partial_words, "f32", "99.0"),
        ("flags", flags_words, "i32", 99),
    ]
    tensors += [
        (key, words, "f32", "99.0")
        for key in ("output", "first", "fallback", "invalid")
    ]
    o.scenario(
        name,
        tensors,
        args,
        approx={
            key: (2e-5, 2e-5)
            for key in (
                "parts",
                "saved_parts",
                "output",
                "first",
                "fallback",
            )
        },
    )
    Path(destination).write_text("".join(o.lines))


def merge_cases(h, raw, destination):
    """Independent unnormalized-state, empty and shifted-maximum witnesses."""
    o = h.Emit()
    o.add(
        "func.decl @llm.attention.merge_partial_f32(%m:f32,%s:f32,%a:f32,%pm:f32,%ps:f32,%pa:f32) -> (f32,f32,f32)"
    )
    o.add("""kernel.def @h512.merge_fixture() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%parts:buffer,%output:buffer) {
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %three = index.constant 3 : index
  %negative = scalar.constant -3.4028234663852886e+38 : f32
  %zf = scalar.constant 0.0 : f32
  %in = buffer.view %parts[%origin] : buffer -> view<3x3xf32>
  %out = buffer.view %output[%origin] : buffer -> view<4xf32>
  %m,%s,%a = scf.for %p = [%zero to %three step %one](%om=%negative:f32,%os=%zf:f32,%oa=%zf:f32) -> (f32,f32,f32) {
    %pm = view.load %in[%p,0] : view<3x3xf32> -> f32
    %ps = view.load %in[%p,1] : view<3x3xf32> -> f32
    %pa = view.load %in[%p,2] : view<3x3xf32> -> f32
    %nm,%ns,%na = func.call @llm.attention.merge_partial_f32(%om,%os,%oa,%pm,%ps,%pa) : (f32,f32,f32,f32,f32,f32) -> (f32,f32,f32)
    scf.yield %nm,%ns,%na : f32,f32,f32
  }
  %nonempty = scalar.cmpf ogt,%s,%zf : f32
  %value = scf.if %nonempty -> (f32) {
    %v = scalar.divf %a,%s : f32
    scf.yield %v : f32
  } else {
    scf.yield %zf : f32
  }
  view.store %m,%out[0] : f32,view<4xf32>
  view.store %s,%out[1] : f32,view<4xf32>
  view.store %a,%out[2] : f32,view<4xf32>
  view.store %value,%out[3] : f32,view<4xf32>
  kernel.return
}""")
    empty = (float("nan"), 0.0, float("nan"))
    cases = [
        (empty, empty, empty),
        (empty, (-100.0, 2.0, 6.0), (0.0, 1.0, 5.0)),
        ((3.0, 2.0, 8.0), (-1.0, 4.0, 4.0), (2.0, 1.0, 9.0)),
        ((80.0, 1.0, 3.0), (-80.0, 2.0, 8.0), empty),
    ]
    args = ["parts", "output"]
    for ordinal, states in enumerate(cases):
        name = f"split_merge_{ordinal}"
        live = [state for state in states if state[1] > 0]
        maximum = max(s[0] for s in live) if live else h.F(-3.4028234663852886e38)
        denominator = math.fsum(s[1] * math.exp(s[0] - maximum) for s in live)
        numerator = math.fsum(s[2] * math.exp(s[0] - maximum) for s in live)
        result = [
            h.F(v)
            for v in (
                maximum,
                denominator,
                numerator,
                numerator / denominator if denominator else 0,
            )
        ]
        copy(h, raw, o, name + ".parts", packed([v for state in states for v in state]))
        copy(h, raw, o, name + ".output", packed(result))
        o.func(name + ".init", args)
        o.add(f"  func.call @{name}.parts(%parts) : (buffer)")
        o.end()
        o.func(name + ".expected", args)
        o.add(f"  func.call @{name}.output(%output) : (buffer)")
        o.end()
        o.command(
            name + ".actual",
            args,
            "  kernel.launch @h512.merge_fixture(%parts,%output) : (buffer,buffer)",
        )
        o.scenario(
            name,
            [("parts", 9, "f32", "99.0"), ("output", 4, "f32", "99.0")],
            args,
            approx={"output": (2e-5, 2e-5)},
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
    elif kind == "decode_attention":
        attention(h, raw, destination, int(H), 128, visible_keys=int(C))
    elif kind in ("split_attention", "split_shifted", "split_edges"):
        attention(
            h,
            raw,
            destination,
            int(H),
            128,
            visible_keys=int(C),
            split_compare=True,
            shifted=kind == "split_shifted",
            edges=kind == "split_edges",
        )
    elif kind == "split_replay":
        split_replay(h, raw, destination)
    elif kind == "split_merge":
        merge_cases(h, raw, destination)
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
