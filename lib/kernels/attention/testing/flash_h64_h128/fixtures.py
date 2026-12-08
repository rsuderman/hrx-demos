#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent original-policy and donor32K anchors over one actual Llama geometry.

The device subject imports maintained kernels. Host references reconstruct logical
Q/K/V and both visible arithmetic policies, without reading a device result.
"""

import importlib.util
from functools import lru_cache
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


SCALE = f32(1 / math.sqrt(128))
C, QH, KH, H, CAPACITY = 32, 24, 8, 128, 512
GQA = 3


def key(token, head):
    return ((token * 3 + head) % 13 - 6) / 64, ((token + head * 5) % 11 - 5) / 64


def value(token, head, d):
    return ((token * 7 + head * 3 + d) % 17 - 8) / 128


def query(row, head):
    return (row % 7 - 3) / 16 + 2**-14, (head % 5 - 2) / 32


def dimensions(profile):
    if profile == "dense":
        return list(range(H))
    return (
        [16 * f + f % 3 for f in range(H // 16)]
        if profile == "channels"
        else (
            [0]
            if profile in ("underflow", "query_residual", "normalized")
            else [0, H // 2]
        )
    )


def query_values(row, head, profile):
    if profile == "dense":
        return [
            (((row + 1) * (d + 3) + head * 7) % 31 - 15) / 64 + 2**-17 * (d % 3 - 1)
            for d in range(H)
        ]
    if profile == "channels":
        return [
            (row % 7 - 3 + head % 3 + f % 5) / 32 + (2**-14 if f == 0 else 0)
            for f in range(H // 16)
        ]
    if profile == "query_residual":
        return [f32(1 + 2**-11 + 2**-23)]
    if profile == "normalized":
        return [0.0]
    if profile == "underflow":
        return [f32(1 / SCALE)]
    return query(row, head)


def key_values(token, head, profile):
    if profile == "dense":
        return [(((token + 1) * (d + 1) + head * 11) % 29 - 14) / 32 for d in range(H)]
    if profile == "channels":
        return [
            ((token * (f + 1) + head * (f + 2) + f) % 13 - 6) / 128
            for f in range(H // 16)
        ]
    if profile == "query_residual":
        return [16.0 if token == 0 else -16.0]
    if profile == "normalized":
        return [0.0]
    if profile == "underflow":
        return [0.0 if token == 0 else -18.0]
    return key(token, head)


def column_count(profile):
    return (
        17
        if profile in ("channels", "dense")
        else (1 if profile in ("underflow", "query_residual", "normalized") else 4)
    )


def logical_value(token, head, d, profile):
    if profile == "dense":
        return ((token * 7 + head * 3 + d) % 17 - 8) / 4
    if profile == "query_residual":
        return 1.0 if token == 0 else -1.0
    if profile == "normalized":
        return 1.0 if token == 0 else 0.0
    return (
        (0.0 if token == 0 else 1.0)
        if profile == "underflow"
        else value(token, head, d)
    )


def fixture_cases(precise, continuation, gqa4_role):
    cases = [
        (32, 256),
        (17, 256),
        (32, CAPACITY - 24),
        (17, 240),
        (16, 256),
        (0, 0),
        (-1, 0),
        (33, 0),
        (32, -1),
        (32, CAPACITY),
        (32, CAPACITY - 8),
    ]
    cases = [(count, base, "base") for count, base in cases]
    if precise:
        cases += [
            (32, 0, "base"),
            (17, 0, "base"),
            (32, 240, "base"),
            (17, 256, "channels"),
            (32, 240, "channels"),
            (32, 256, "underflow"),
            (32, 247, "base"),
            (32, 247, "channels"),
            (32, 256, "query_residual"),
            (32, 0, "normalized"),
            (32, 0, "channels"),
        ]
    if continuation and C != 32:
        if C >= 128:
            cases = [
                (C, 256, "base"),
                (17, 256, "base"),
                (C, CAPACITY - 24, "base"),
                (16, 256, "base"),
                (17, 0, "base"),
                (C + 1, 0, "base"),
            ]
        else:
            cases = [
                (C, 256, "base"),
                (17, 256, "base"),
                (C, CAPACITY - 8, "base"),
                (16, 256, "base"),
                (0, 0, "base"),
                (-1, 0, "base"),
                (C + 1, 0, "base"),
                (C, -1, "base"),
                (C, CAPACITY, "base"),
                (min(C, 17), 0, "base"),
            ]
        cases = list(dict.fromkeys(cases))
        if C == 128:
            cases += [
                # Retain the already-measured ordinary C128 lower-edge control.
                (65, 256, "base"),
                (127, 256, "base"),
                (128, 255, "base"),
                (128, 384, "base"),
                (128, 0, "base"),
            ]
    if continuation and C == 32:
        cases.append((32, 256, "dense"))
    if gqa4_role:
        cases = [(17, 240, "channels"), (17, 256, "query_residual")]
    return cases


@lru_cache(maxsize=None)
def reference(
    row, head, base, count, staged, precise=False, profile="base", ordinary=False
):
    p = base + row
    q = query_values(row, head, profile)
    if staged and not precise:
        q = tuple(map(half, q))
    scores = [
        f32(
            f32(
                math.fsum(x * y for x, y in zip(q, key_values(t, head // GQA, profile)))
            )
            * SCALE
        )
        for t in range(p + 1)
    ]
    if staged and precise:
        components = [(half(x), half(f32(x - half(x)))) for x in q]
        scores = []
        dims = dimensions(profile)
        groups = [
            [j for j, dim in enumerate(dims) if first <= dim < first + 16]
            for first in range(0, H, 16)
        ]
        for t in range(p + 1):
            acc = 0.0
            kvals = key_values(t, head // GQA, profile)
            # Match the source contraction groups:16 highQ products, then
            # 16 residualQ products per fragment. Exact host sums are an
            # independent contraction anchor, not an ISA-rounding emulator.
            for group in groups:
                for part in (0, 1):
                    dot = math.fsum(components[j][part] * kvals[j] for j in group)
                    acc = f32(acc + dot)
            scores.append(f32(acc * SCALE))
    columns = column_count(profile)
    values = [
        [logical_value(t, head // GQA, d, profile) for d in range(columns)]
        for t in range(p + 1)
    ]
    if not staged:
        m = max(scores)
        weights = [f32(math.exp(f32(s - m))) for s in scores]
        denominator = f32(math.fsum(weights))
        probabilities = [f32(w / denominator) for w in weights]
        small = not ordinary and p < 256 and count <= 3
        blas = not ordinary and p < 256 and count > 16
        result = []
        for d in range(columns):
            acc = 0.0
            if small:
                for first in range(0, len(values), 2):
                    products = [
                        half(half(probabilities[t]) * values[t][d])
                        for t in range(first, min(first + 2, len(values)))
                    ]
                    acc = f32(acc + f32(sum(products)))
            else:
                for t, prob in enumerate(probabilities):
                    acc = f32(acc + (half(prob) if blas else prob) * values[t][d])
            result.append(half(acc) if blas else acc)
        return result
    if precise and p < 256 and count > 16:
        # Same32-key score/max/sum pass as device; normalize BEFORE half P,
        # then preserve the existing final output-half boundary.
        m, denominator = -3e38, 0.0
        for first in range(0, len(scores), 32):
            block = scores[first : first + 32]
            new_m = max(m, *block)
            alpha = f32(math.exp(f32(m - new_m)))
            weights = [f32(math.exp(f32(x - new_m))) for x in block]
            denominator = f32(f32(denominator * alpha) + f32(math.fsum(weights)))
            m = new_m
        probabilities = [
            half(f32(f32(math.exp(f32(x - m))) / denominator)) for x in scores
        ]
        result = []
        for d in range(columns):
            acc = 0.0
            for t, prob in enumerate(probabilities):
                acc = f32(acc + prob * values[t][d])
            result.append(half(acc))
        return result
    # Donor probabilities are UNNORMALIZED halves for PV only; denominator
    # always uses unrounded F32 probabilities, and rescales once per32 keys.
    m, denominator, numerator = -3e38, 0.0, [0.0] * columns
    for first in range(0, len(scores), 32):
        block = scores[first : first + 32]
        new_m = max(m, *block)
        alpha = f32(math.exp(f32(m - new_m)))
        weights = [f32(math.exp(f32(s - new_m))) for s in block]
        denominator = f32(f32(denominator * alpha) + f32(math.fsum(weights)))
        for d in range(columns):
            acc = f32(numerator[d] * alpha)
            if precise:
                # PV likewise contracts16 highP products then16 residualP
                # products; retain the native-policy oracle independently.
                for block in range(0, len(weights), 16):
                    high = [half(f32(4096 * w)) for w in weights[block : block + 16]]
                    low = [
                        half(f32(f32(4096 * w) - hi))
                        for w, hi in zip(weights[block : block + 16], high)
                    ]
                    for parts in (high, low):
                        dot = math.fsum(
                            part * values[first + block + j][d]
                            for j, part in enumerate(parts)
                        )
                        acc = f32(acc + dot)
            else:
                for i, weight in enumerate(weights):
                    acc = f32(acc + half(weight) * values[first + i][d])
            numerator[d] = acc
        m = new_m
    return [f32(x / f32(denominator * (4096 if precise else 1))) for x in numerator]


def pack(values, kind="f"):
    return struct.pack("<" + kind * len(values), *values)


def emit(
    helper,
    raw,
    destination,
    precise=False,
    continuation=False,
    native_packet=False,
    gqa4_role=False,
    donor_paired=False,
    donor_direct_group=0,
    donor_ordinary=False,
    donor_padded_kv=False,
    precision_group=0,
    precision_groups=1,
):
    assert precision_groups > 0 and 0 <= precision_group < precision_groups
    assert precision_groups == 1 or (precise and (not continuation or C == 32))
    out = helper.Emit()
    args = ["control", "map", "query", "cache", "output"]
    out.add(
        "kernel.decl @llama32_attention_rows(%C:index) launch(%layer:index,%cache_base:offset,%phase:index,%co:offset,%begin:index,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
    )
    out.add(
        "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa3(%C:index,%KH:index) launch(%C:index,%KH:index,%capacity:index,%pool:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
    )
    out.add(
        "func.decl @llm.attention.flash_prefill_counts(%C:index,%KH:index,%capacity:index,%minimum_active:index,%minimum_position:index,%co:offset,%control:buffer) -> (index,index)"
    )
    out.add(
        "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa3_bulk(%C:index,%launch_kh:index) launch(%C:index,%KH:index,%capacity:index,%pool:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
    )
    out.add(
        "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa3_precise_bulk(%C:index,%launch_kh:index,%prefix_limit:index) launch(%C:index,%KH:index,%prefix_limit:index,%capacity:index,%pool:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
    )
    if donor_direct_group:
        out.add(
            f"kernel.decl @llm.platform.attention.loomfun_flash2_h128_gqa{donor_direct_group}(%C:index,%KH:index) launch(%C:index,%capacity:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
    if continuation:
        out.add(
            "template.decl @loomify.llama.attend_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cache_base:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
    if donor_ordinary:
        out.add(
            f"template.decl @llm.decoder.attend_h{H}(%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%capacity:index,%pool:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
        out.add(
            f"kernel.decl @llm.decoder.attention_rows_h{H}(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%capacity:index,%pool:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
    # Native3word packet has no trailing epoch fields; preserve its opaque word.
    control_words = 3 if native_packet else 9
    cache_width = KH * H + (64 if donor_padded_kv else 0)
    ko, vo, co, mo = (
        64,
        64 + CAPACITY * cache_width * 2,
        (0 if native_packet else 16),
        16,
    )
    cache_bytes = vo + CAPACITY * cache_width * 2 + 64
    mapping = [3, 6, 1, 4, 7, 2, 5, 0]
    cases = fixture_cases(precise, continuation, gqa4_role)
    if donor_paired:
        # Independent declared-F16 oracle; baseline keeps its original policy.
        cases = [
            (C, 0, "channels"),
            (C, 256, "base"),
            (C, CAPACITY - C, "base"),
            (17, 0, "base"),
            (C + 1, 0, "base"),
            (C, -1, "base"),
            (C, CAPACITY - 8, "base"),
            (C, 0, "query_residual"),
        ]
        if donor_direct_group:
            cases = [(C, 0, "channels"), (C, 256, "base"), (C, 0, "query_residual")]
    cases = [
        case
        for case_index, case in enumerate(cases)
        if case_index % precision_groups == precision_group
    ]
    profiles = list(dict.fromkeys(profile for _, _, profile in cases))
    for profile in profiles:
        cache = bytearray(b"\xcd" * cache_bytes)
        dims = dimensions(profile)
        columns = column_count(profile)
        for t in range(CAPACITY):
            physical = mapping[t // 64] * 64 + t % 64
            for head in range(KH):
                ks = [0.0] * H
                for d, x in zip(dims, key_values(t, head, profile)):
                    ks[d] = x
                offset = (physical * cache_width + head * H) * 2
                struct.pack_into(f"<{H}e", cache, ko + offset, *ks)
                struct.pack_into(
                    f"<{H}e",
                    cache,
                    vo + offset,
                    *[logical_value(t, head, d % columns, profile) for d in range(H)],
                )
        raw.blob_initializer(out, "flash.cache." + profile, [(0, bytes(cache))])
    for count, base, profile in cases:
        active = (
            min(count, CAPACITY - base)
            if 0 < count <= C and 0 <= base < CAPACITY
            else 0
        )
        q = [math.nan] * (C * QH * H)
        for r in range(active):
            for head in range(QH):
                at = (r * QH + head) * H
                q[at : at + H] = [0.0] * H
                for d, x in zip(dimensions(profile), query_values(r, head, profile)):
                    q[at + d] = x
        case_name = f"c{C}_a{active}_n{count}_b{base}".replace("-", "m")
        if profile != "base":
            case_name += "_" + profile
        raw.blob_initializer(out, case_name + ".q", [(0, pack(q))])
        for route in ["baseline", "candidate"]:
            name = route + "_" + case_name
            expected = [0.0] * len(q)
            legacy = [0.0] * len(q)
            staged = route == "candidate" and (
                (
                    active >= 17
                    if gqa4_role
                    else (C == 128 and active == 128 and base == 256)
                )
                if continuation
                else (active > 16 and (precise or base >= 256))
            )
            if donor_paired:
                staged = (
                    route == "candidate"
                    and active == C
                    and C % 16 == 0
                    and not donor_padded_kv
                )
            for r in range(active):
                for head in range(QH):
                    v = reference(
                        r,
                        head,
                        base,
                        count,
                        staged,
                        precise=precise,
                        profile=profile,
                        ordinary=donor_ordinary,
                    )
                    old = reference(
                        r,
                        head,
                        base,
                        count,
                        False,
                        profile=profile,
                        ordinary=donor_ordinary,
                    )
                    start = (r * QH + head) * H
                    expected[start : start + H] = [v[d % len(v)] for d in range(H)]
                    legacy[start : start + H] = [old[d % len(old)] for d in range(H)]
            if not donor_paired:
                assert all(
                    abs(a - b) <= 3e-6 + 1e-5 * abs(b) for a, b in zip(expected, legacy)
                ), name
            compare_legacy = route == "candidate" and staged and not donor_paired
            gold_name = (
                "baseline_" + case_name if route == "candidate" and not staged else name
            )
            # Frozen native region allowance, not fitted to device observations.
            # Keep candidate's staged-policy and baseline-policy checks separate.
            if gold_name == name:
                raw.blob_initializer(out, name + ".gold", [(0, pack(expected))])
            if compare_legacy:
                raw.blob_initializer(out, name + ".legacy", [(0, pack(legacy))])
            out.func(name + ".init", args)
            out.add(f"  func.call @flash.cache.{profile}(%cache):(buffer)")
            out.add(f"  func.call @{case_name}.q(%query):(buffer)")
            out.view("control", control_words, "i32")
            words = (
                [count, base, 0x13579BDF] if native_packet else [count, base, 0, 0, 1]
            )
            for i, word in enumerate(words):
                out.put("control", i + co // 4, word, control_words, "i32")
            out.view("map", 12, "i32")
            for i, block in enumerate(mapping):
                out.put("map", i + 4, block if active else -1, 12, "i32")
            out.end()
            expected_suffixes = ["expected"]
            if compare_legacy:
                expected_suffixes.append("legacy_expected")
            for suffix in expected_suffixes:
                source_name = (
                    gold_name + ".gold" if suffix == "expected" else name + ".legacy"
                )
                out.func(name + "." + suffix, args)
                out.add(f"  func.call @{source_name}(%output):(buffer)")
                out.end()
            body = "\n".join(
                f"  %{k}=index.constant {v}:{typ}"
                for k, v, typ in [
                    ("C", C, "index"),
                    ("KH", KH, "index"),
                    ("minimum_active", 17, "index"),
                    ("minimum_position", 0 if precise else 256, "index"),
                    ("prefix_limit", 256, "index"),
                    ("capacity", CAPACITY, "index"),
                    ("pool", CAPACITY, "index"),
                    ("stride", KH * H * 2, "offset"),
                    ("ko", ko, "offset"),
                    ("vo", vo, "offset"),
                    ("co", co, "offset"),
                    ("mo", mo, "offset"),
                    ("origin", 0, "offset"),
                    ("zero", 0, "index"),
                ]
            )
            if route == "baseline":
                body += "\n  kernel.launch @llama32_attention_rows[%C](%zero,%ko,%zero,%co,%zero,%mo,%control,%map,%query,%cache,%output):[index](index,offset,index,offset,index,offset,buffer,buffer,buffer,buffer,buffer)"
            elif not donor_direct_group:
                body += f"\n  %small,%bulk=func.call readonly @llm.attention.flash_prefill_counts(%C,%KH,%capacity,%minimum_active,%minimum_position,%co,%control):(index,index,index,index,index,offset,buffer) -> (index,index)\n  kernel.launch @llama32_attention_rows[%small](%zero,%ko,%zero,%co,%zero,%mo,%control,%map,%query,%cache,%output):[index](index,offset,index,offset,index,offset,buffer,buffer,buffer,buffer,buffer)\n  %scale=scalar.constant {SCALE}:f32\n  kernel.launch @llm.platform.attention.flash_prefill_h128_gqa3_bulk[%C,%bulk](%C,%KH,%capacity,%pool,%scale,%stride,%ko,%vo,%mo,%co,%origin,%origin,%control,%map,%query,%cache,%output):[index,index](index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
            if precise and route == "candidate":
                body = body.replace(
                    "flash_prefill_h128_gqa3_bulk[%C,%bulk](%C,%KH,",
                    "flash_prefill_h128_gqa3_precise_bulk[%C,%bulk,%prefix_limit](%C,%KH,%prefix_limit,",
                )
                body = body.replace(
                    ":[index,index](index,index,index,index,f32,offset",
                    ":[index,index,index](index,index,index,index,index,f32,offset",
                )
            if donor_direct_group and route == "candidate":
                body += f"\n  kernel.launch @llm.platform.attention.loomfun_flash2_h128_gqa{donor_direct_group}[%C,%KH](%C,%capacity,%pool,%stride,%ko,%vo,%mo,%co,%control,%map,%query,%cache,%output):[index,index](index,index,index,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
            if continuation and route == "candidate" and not donor_direct_group:
                # Exercise the production adapter, not copied selection glue.
                body = "\n".join(
                    f"  %{k}=index.constant {v}:{typ}"
                    for k, v, typ in [
                        ("C", C, "index"),
                        ("zero", 0, "index"),
                        ("co", co, "offset"),
                        ("ko", ko, "offset"),
                        ("mo", mo, "offset"),
                    ]
                )
                body += "\n  template.apply<@loomify.llama.attend_rows>(%zero,%zero,%C,%co,%ko,%mo,%control,%map,%query,%cache,%output):(index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
            if donor_ordinary:
                body = "\n".join(
                    f"  %{k}=index.constant {v}:{typ}"
                    for k, v, typ in [
                        ("C", C, "index"),
                        ("QH", QH, "index"),
                        ("KH", KH, "index"),
                        ("zero", 0, "index"),
                        ("layers", 1, "index"),
                        ("capacity", CAPACITY, "index"),
                        ("co", co, "offset"),
                        ("ko", ko, "offset"),
                        ("mo", mo, "offset"),
                    ]
                )
                body += f"\n  %scale=scalar.constant {SCALE}:f32"
                if route == "baseline":
                    body += f"\n  kernel.launch @llm.decoder.attention_rows_h{H}[%C,%QH,%KH](%KH,%zero,%layers,%capacity,%capacity,%scale,%ko,%co,%mo,%control,%map,%query,%cache,%output):[index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
                else:
                    body += f"\n  template.apply<@llm.decoder.attend_h{H}>(%C,%QH,%KH,%zero,%layers,%capacity,%capacity,%scale,%ko,%co,%mo,%control,%map,%query,%cache,%output):(index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
            out.command(name + ".actual", args, body)
            out.scenario(
                name,
                [
                    ("control", control_words, "i32", 99),
                    ("map", 12, "i32", 99),
                    ("query", len(q), "f32", "99.0"),
                    ("cache", cache_bytes // 4, "i32", 99),
                    ("output", len(q), "f32", "99.0"),
                ],
                args,
                approx={"output": (3e-6, 1e-5)},
            )
            # The second scenario checks candidate against original production
            # policy independently of its staged-half conformance gold.
            if compare_legacy:
                alias = name + "_legacy_policy"
                out.func(alias + ".init", args)
                out.add(
                    f"  func.call @{name}.init("
                    + ",".join("%" + a for a in args)
                    + "):(buffer,buffer,buffer,buffer,buffer)"
                )
                out.end()
                out.func(alias + ".expected", args)
                out.add(f"  func.call @{name}.legacy(%output):(buffer)")
                out.end()
                out.command(alias + ".actual", args, body)
                out.scenario(
                    alias,
                    [
                        ("control", control_words, "i32", 99),
                        ("map", 12, "i32", 99),
                        ("query", len(q), "f32", "99.0"),
                        ("cache", cache_bytes // 4, "i32", 99),
                        ("output", len(q), "f32", "99.0"),
                    ],
                    args,
                    approx={"output": (3e-6, 1e-5)},
                )
            out.add(f"check.benchmark<@{name}> @bench_{name}")
            if route == "baseline":
                out.add(f"check.benchmark<@{name}> @bench_{name}_control")
    Path(destination).write_text("".join(out.lines))


def emit_routes(
    helper,
    destination,
    full_chunk=False,
    ordinary_full=False,
    ordinary_pair=False,
    include_marker=True,
    ordinary_partial=False,
):
    """Capture actual GPU-selected complementary extents, outside any score."""
    ordinary_full = ordinary_full or ordinary_pair or ordinary_partial
    out = helper.Emit()
    if include_marker:
        out.add(
            "func.decl readonly @llm.attention.flash_prefill_counts(%C:index,%KH:index,%capacity:index,%minimum_active:index,%minimum_position:index,%co:offset,%control:buffer) -> (index,index)"
        )
    if full_chunk:
        out.add(
            "func.decl readonly @llm.attention.flash_prefill_full_chunk_counts(%C:index,%KH:index,%capacity:index,%required_base:index,%co:offset,%control:buffer) -> (index,index)"
        )
    marker = """
kernel.def @flash.fixture.mark_route(%groups:index) {
  %one=index.constant 1:index
  kernel.launch.config workgroups(%one,%groups,%one) workgroup_size(%one,%one,%one):index
} launch(%slot0:index,%markers:buffer) {
  %slot=index.assume %slot0 [range(%slot0,0,1)]:index
  %zero=index.constant 0:index
  %gid=kernel.workgroup.id<y>:index
  %first=index.cmp eq,%gid,%zero:index
  scf.if %first {
    %origin=index.constant 0:offset
    %view=buffer.view %markers[%origin]:buffer -> view<2xi32>
    %one=scalar.constant 1:i32
    view.store %one,%view[%slot]:i32,view<2xi32>
  }
  kernel.return
}
"""
    if ordinary_full:
        marker = marker.replace(
            "%one=scalar.constant 1:i32",
            "%extent=kernel.workgroup.count<y>:index\n    %one=index.cast %extent:index to i32",
        )
    if ordinary_pair:
        marker = marker.replace(
            "@flash.fixture.mark_route(%groups:index)",
            "@flash.fixture.mark_route(%groups:index,%divisor:index)",
        ).replace(
            "kernel.launch.config workgroups(%one,%groups,%one)",
            "%delta=index.sub %divisor,%one:index\n  %rounded=index.add %groups,%delta:index\n  %physical_groups=index.div %rounded,%divisor:index\n  kernel.launch.config workgroups(%one,%physical_groups,%one)",
        )
    if include_marker:
        out.add(marker)
    args = ["control", "markers"]
    cases = [
        (32, 32, 256),
        (32, 32, 0),
        (32, 17, 256),
        (32, 16, 256),
        (32, 0, 0),
        (32, -1, 0),
        (32, 33, 256),
        (32, 32, -1),
        (32, 32, 512),
        (32, 32, 488),
        (32, 32, 504),
        (17, 17, 256),
        (128, 128, 256),
        (512, 512, 256),
        (16, 16, 256),
        (1, 1, 256),
    ]
    if full_chunk:
        cases = [
            (128, 128, 256),
            (128, 127, 256),
            (128, 129, 256),
            (128, 17, 256),
            (128, 128, 0),
            (128, 128, 255),
            (128, 128, 384),
            (128, 128, 488),
            (128, 0, 0),
            (128, -1, 256),
            (128, 128, -1),
        ]
    if ordinary_full:
        cases = [
            (128, 128, 0),
            (128, 128, 128),
            (128, 128, 256),
            (128, 128, 384),
            (128, 127, 256),
            (128, 65, 256),
            (128, 17, 256),
            (128, 0, 0),
            (128, -1, 0),
            (128, 129, 256),
            (128, 128, -1),
            (128, 128, 500),
            (128, 1, 511),
        ]
    if ordinary_partial:
        cases = [
            (128, 16, 0),
            (128, 17, 0),
            (128, 65, 256),
            (128, 128, 495),
            (128, 128, 500),
            (128, 129, 0),
            (128, 128, -1),
            (32, 17, 256),
        ]
    cases = [
        (rows, count, base, origin)
        for rows, count, base in cases
        for origin in (
            [0, 12]
            if ordinary_partial
            else [0, 12, 16] if ordinary_full else [0, 16] if full_chunk else [0]
        )
    ]
    for rows, count, base, origin in cases:
        name = f"route_c{rows}_n{count}_b{base}".replace("-", "m")
        if full_chunk or ordinary_full:
            name += f"_co{origin}"
        active = (
            min(count, CAPACITY - base)
            if 0 < count <= rows and 0 <= base < CAPACITY
            else 0
        )
        selected = (
            active == rows and base == 256
            if full_chunk
            else active >= 17 and base >= 256
        )
        if ordinary_full:
            selected = (
                active >= 17
                if ordinary_partial
                else count == rows and 0 <= base and base + rows <= CAPACITY
            )
        control_words = 3 if origin == 0 else 9
        out.func(name + ".init", args)
        out.view("control", control_words, "i32")
        for i, v in enumerate([count, base, 0x13579BDF]):
            out.put("control", i + origin // 4, v, control_words, "i32")
        out.view("markers", 2, "i32")
        for i in range(2):
            out.put("markers", i, 0, 2, "i32")
        out.end()
        out.func(name + ".expected", args)
        out.view("markers", 2, "i32")
        expected_extents = (
            [
                0 if selected else ((rows + 1) // 2 if ordinary_pair else rows),
                (
                    (8 if ordinary_pair else 4 if ordinary_partial else 2)
                    if selected
                    else 0
                ),
            ]
            if ordinary_full
            else [int(not selected), int(selected)]
        )
        for i, v in enumerate(expected_extents):
            out.put("markers", i, v, 2, "i32")
        out.end()
        body = "\n".join(
            f" %{k}=index.constant {v}:{typ}"
            for k, v, typ in [
                ("C", rows, "index"),
                (
                    "KH",
                    (
                        8
                        if ordinary_pair
                        else 4 if ordinary_partial else 2 if ordinary_full else 8
                    ),
                    "index",
                ),
                ("capacity", CAPACITY, "index"),
                (
                    "minimum_active",
                    rows if ordinary_full and not ordinary_partial else 17,
                    "index",
                ),
                ("minimum_position", 0 if ordinary_full else 256, "index"),
                ("co", origin, "offset"),
                ("zero", 0, "index"),
                ("one", 1, "index"),
            ]
        )
        if full_chunk:
            body += "\n %small,%bulk=func.call readonly @llm.attention.flash_prefill_full_chunk_counts(%C,%KH,%capacity,%minimum_position,%co,%control):(index,index,index,index,offset,buffer) -> (index,index)"
        else:
            body += "\n %small,%bulk=func.call readonly @llm.attention.flash_prefill_counts(%C,%KH,%capacity,%minimum_active,%minimum_position,%co,%control):(index,index,index,index,index,offset,buffer) -> (index,index)"
        if ordinary_pair:
            body += "\n %two=index.constant 2:index\n kernel.launch @flash.fixture.mark_route[%small,%two](%zero,%markers):[index,index](index,buffer)\n kernel.launch @flash.fixture.mark_route[%bulk,%one](%one,%markers):[index,index](index,buffer)"
        else:
            body += "\n kernel.launch @flash.fixture.mark_route[%small](%zero,%markers):[index](index,buffer)\n kernel.launch @flash.fixture.mark_route[%bulk](%one,%markers):[index](index,buffer)"
        out.command(name + ".actual", args, body)
        out.scenario(
            name,
            [("control", control_words, "i32", 99), ("markers", 2, "i32", 99)],
            args,
        )
    text = "".join(out.lines)
    if ordinary_full and not (ordinary_pair or ordinary_partial):
        text += emit_donor_routes(helper)
    if destination is None:
        return text
    Path(destination).write_text(text)


def emit_donor_routes(helper, h64=False, h64_group=7):
    """Check the caller policy and complementary routes at the cache boundary."""
    out = helper.Emit()
    out.add("""
func.decl readonly @llm.attention.flash_prefill_donor_counts(%C:index,%KH:index,%capacity:index,%minimum_active:index,%minimum_position:index,%co:offset,%control:buffer,%direct_shape:i1,%allow_continuation:i1) -> (index,index,index)

kernel.def @flash.fixture.record_donor_routes(%groups:index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%groups,%one) workgroup_size(%one,%one,%one) : index
} launch(%slot0:index,%routes:buffer) {
  %slot = index.assume %slot0 [range(%slot0,0,2)] : index
  %zero = index.constant 0 : index
  %gid = kernel.workgroup.id<y> : index
  %first = index.cmp eq, %gid, %zero : index
  scf.if %first {
    %origin = index.constant 0 : offset
    %v = buffer.view %routes[%origin] : buffer -> view<3xi32>
    %groups = kernel.workgroup.count<y> : index
    %extent = index.cast %groups : index to i32
    view.store %extent,%v[%slot] : i32, view<3xi32>
  }
  kernel.return
}
""")
    cases = [
        (8, True, 512, 65, (0, 0, 8)),
        (8, True, 512, 3584, (0, 0, 8)),
        (8, True, 512, 3585, (0, 8, 0)),
        (8, True, 512, 4080, (512, 0, 0)),
        (8, True, 511, 65, (0, 8, 0)),
        (8, False, 512, 0, (0, 0, 8)),
        (8, False, 512, 65, (0, 8, 0)),
        (2, False, 512, 0, (0, 0, 2)),
        (2, False, 512, 65, (0, 2, 0)),
    ]
    if h64:
        cases = [
            (2, True, 512, 0, (0, 0, 2)),
            (2, True, 512, 1, (0, 0, 2)),
            (2, True, 512, 32768 - 512, (0, 0, 2)),
            (2, True, 512, 32768 - 511, (0, 2, 0)),
            (2, True, 512, 32768, (0, 2, 0)),
            (2, True, 511, 0, (0, 2, 0)),
            (2, True, 17, 0, (0, 2, 0)),
            (2, True, 16, 0, (512, 0, 0)),
            (2, True, 513, 0, (512, 0, 0)),
            (2, True, 512, -1, (512, 0, 0)),
            (2, True, 512, 65536 - 8, (512, 0, 0)),
            (128 // h64_group, True, 512, 0, (0, 0, 128 // h64_group)),
            (128 // h64_group + 1, True, 512, 0, (0, 128 // h64_group + 1, 0)),
            (2, False, 512, 0, (0, 2, 0)),
        ]
    for heads, allow, count, base, expected in cases:
        name = f"donor_h{heads}_continue{int(allow)}_n{count}_b{base}"
        args = ["control", "routes"]
        out.func(name + ".init", args)
        out.view("control", 5, "i32")
        out.put("control", 3, count, 5, "i32")
        out.put("control", 4, base, 5, "i32")
        out.zero("routes", 3, "i32")
        out.end()
        out.func(name + ".expected", args)
        out.view("routes", 3, "i32")
        for index, value in enumerate(expected):
            out.put("routes", index, value, 3, "i32")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %rows = index.constant 512 : index
  %heads = index.constant {heads} : index
  %capacity = index.constant 4096 : index
  %minimum = index.constant 17 : index
  %zero = index.constant 0 : index
  %origin = index.constant 12 : offset
  %enabled = scalar.constant true : i1
  %allow = scalar.constant {str(allow).lower()} : i1
  %scalar,%bulk,%donor = func.call readonly @llm.attention.flash_prefill_donor_counts(%rows,%heads,%capacity,%minimum,%zero,%origin,%control,%enabled,%allow) : (index,index,index,index,index,offset,buffer,i1,i1) -> (index,index,index)
  %one = index.constant 1 : index
  %two = index.constant 2 : index
  kernel.launch @flash.fixture.record_donor_routes[%scalar](%zero,%routes) : [index](index,buffer)
  kernel.launch @flash.fixture.record_donor_routes[%bulk](%one,%routes) : [index](index,buffer)
  kernel.launch @flash.fixture.record_donor_routes[%donor](%two,%routes) : [index](index,buffer)""",
        )
        out.scenario(
            name, [("control", 5, "i32", 99), ("routes", 3, "i32", 99)], ["routes"]
        )
    if h64:
        # An actual dynamic zero grid must not touch deliberately tiny buffers.
        # This catches a positive-only launch assumption erasing suppression,
        # which route-count markers alone cannot detect.
        out.add(
            "kernel.decl @llm.decoder.attention_rows_h64_or_empty(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%capacity:index,%pool:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
        name = "h64_disabled_grid_no_access"
        args = ["control", "map", "query", "cache", "output"]
        out.func(name + ".init", args)
        out.view("control", 5, "i32")
        out.put("control", 3, 32, 5, "i32")
        out.put("control", 4, 0, 5, "i32")
        out.end()
        out.func(name + ".expected", args)
        out.end()
        out.command(
            name + ".actual",
            args,
            """  %rows = index.constant 32 : index
  %heads = index.constant 2 : index
  %capacity = index.constant 512 : index
  %minimum = index.constant 17 : index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %origin = index.constant 12 : offset
  %offzero = index.constant 0 : offset
  %enabled = scalar.constant true : i1
  %allow = scalar.constant true : i1
  %native,%bulk,%donor = func.call readonly @llm.attention.flash_prefill_donor_counts(%rows,%heads,%capacity,%minimum,%zero,%origin,%control,%enabled,%allow) : (index,index,index,index,index,offset,buffer,i1,i1) -> (index,index,index)
  kernel.launch @llm.decoder.attention_rows_h64_or_empty[%native,%qh,%heads](%heads,%zero,%one,%capacity,%capacity,%scale,%offzero,%origin,%offzero,%control,%map,%query,%cache,%output) : [index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)""",
        )
        out.scenario(
            name,
            [
                ("control", 5, "i32", 99),
                ("map", 4, "i32", 99),
                ("query", 4, "f32", "99.0"),
                ("cache", 4, "i32", 99),
                ("output", 4, "f32", "99.0"),
            ],
            args,
        )
    text = "".join(out.lines)
    if h64:
        text = text.replace(
            "flash_prefill_donor_counts", "flash_prefill_h64_donor_counts"
        )
        text = text.replace(",%allow_continuation:i1", "").replace(",%allow)", ")")
        text = text.replace("buffer,i1,i1)", "buffer,i1)")
        text = text.replace(
            "%capacity = index.constant 4096", "%capacity = index.constant 65536"
        )
        text = (
            "func.decl pure @llm.attention.flash2_h64_geometry(%rows:index,%qh:index,%kh:index,%h:index,%capacity:index,%pool:index,%scale:f32,%stride:offset) -> (i1)\n"
            + text
        )
        text = text.replace("  %enabled = scalar.constant true : i1\n", "")
        for allow in ("true", "false"):
            line = f"  %allow = scalar.constant {allow} : i1\n"
            scale = "0.125" if allow == "true" else "0.25"
            geometry = f"""  %h = index.constant 64 : index
  %group = index.constant {h64_group} : index
  %qh = index.mul %heads, %group : index
  %kv = index.mul %heads, %h : index
  %half = index.constant 2 : offset
  %stride = index.scale %kv, %half : index, offset -> offset
  %scale = scalar.constant {scale} : f32
  %enabled = func.call pure @llm.attention.flash2_h64_geometry(%rows,%qh,%heads,%h,%capacity,%capacity,%scale,%stride) : (index,index,index,index,index,index,f32,offset) -> (i1)
"""
            text = text.replace(line, geometry)
    return text


def emit_qk_finite_policy(helper, destination):
    """Actual wave-wide admission, not undefined nonfinite softmax arithmetic."""
    out = helper.Emit()
    args = ["k", "q", "low", "out"]
    out.add(
        "func.decl @llm.attention.flash_finite_fragment(%k:vector<16xf16>,%q:vector<16xf16>,%low:vector<16xf16>) -> (i1)"
    )
    out.add("""
target.decl @llm.platform.attention.flash_prefill.wave32
kernel.def target(@llm.platform.attention.flash_prefill.wave32) @flash.fixture.qk_finite() {
  %one=index.constant 1:index
  %threads=index.constant 128:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%k:buffer,%q:buffer,%low:buffer,%out:buffer) {
  %origin=index.constant 0:offset
  %lane=kernel.subgroup.lane.id:index
  %wi=kernel.workitem.id<x>:index
  %sixteen=index.constant 16:index
  %at=index.mul %lane,%sixteen:index
  %kv=buffer.view %k[%origin]:buffer -> view<512xf16>
  %qv=buffer.view %q[%origin]:buffer -> view<512xf16>
  %lv=buffer.view %low[%origin]:buffer -> view<512xf16>
  %ov=buffer.view %out[%origin]:buffer -> view<128xi32>
  %kf=vector.load %kv[%at]:view<512xf16> -> vector<16xf16>
  %qf=vector.load %qv[%at]:view<512xf16> -> vector<16xf16>
  %lf=vector.load %lv[%at]:view<512xf16> -> vector<16xf16>
  %finite=func.call @llm.attention.flash_finite_fragment(%kf,%qf,%lf):(vector<16xf16>,vector<16xf16>,vector<16xf16>) -> (i1)
  %yes=scalar.constant 1:i32
  %no=scalar.constant 0:i32
  %flag=scf.select %finite,%yes,%no:i32
  view.store %flag,%ov[%wi]:i32,view<128xi32>
  kernel.return
}
""")
    cases = [
        ("positive_zero", None, 0, 0.0, True),
        ("negative_zero", None, 0, -0.0, True),
        ("finite_max", None, 0, 65504.0, True),
        ("finite_subnormal", None, 0, 2**-24, True),
        ("nan_k_lane0", "k", 0, math.nan, False),
        ("nan_q_lane31", "q", 31 * 16 + 15, math.nan, False),
        ("nan_low_lane16", "low", 16 * 16 + 7, math.nan, False),
        ("inf_k_lane31", "k", 31 * 16, math.inf, False),
        ("ninf_q_lane0", "q", 15, -math.inf, False),
        ("inf_low_lane15", "low", 15 * 16 + 7, math.inf, False),
        ("ninf_k_lane16", "k", 16 * 16 + 15, -math.inf, False),
        ("finite_mixed", None, 0, 1.0, True),
    ]
    for tag, role, at, value, expected in cases:
        name = "qk_finite_" + tag
        for operand in args[:3]:
            values = [1.0] * 512
            if role is not None:
                if operand == role:
                    values[at] = value
            elif tag == "finite_mixed":
                values = [(-2.0, 3.0, 0.0)[i % 3] for i in range(512)]
            elif tag in ("finite_max", "finite_subnormal"):
                values = [value if i % 2 else -value for i in range(512)]
            else:
                values = [value] * 512
            payload = b"".join(struct.pack("<e", v) for v in values).hex()
            out.add(f'global.rodata.def @{name}.{operand}_bytes = bytes("{payload}")')
        out.func(name + ".init", args)
        out.add("  %size=index.constant 1024:offset")
        for operand in args[:3]:
            out.add(
                f"  %{operand}_source=global.load @{name}.{operand}_bytes:buffer\n  buffer.copy %{operand}_source[%origin],%{operand}[%origin],%size"
            )
        out.end()
        out.func(name + ".expected", args)
        out.add(f"""  %z=index.constant 0:index
  %one=index.constant 1:index
  %size=index.constant 128:index
  %flag=scalar.constant {int(expected)}:i32
  %ov=buffer.view %out[%origin]:buffer -> view<128xi32>
  scf.for %i=[%z to %size step %one] {{
    view.store %flag,%ov[%i]:i32,view<128xi32>
  }}""")
        out.end()
        out.command(
            name + ".actual",
            args,
            "  kernel.launch @flash.fixture.qk_finite[](%k,%q,%low,%out):[](buffer,buffer,buffer,buffer)",
        )
        out.scenario(
            name,
            [(a, 512, "f16", 0.0) for a in args[:3]] + [("out", 128, "i32", -99)],
            ["out"],
        )
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    files = {Path(p).name: p for p in sys.argv[1:-1]}
    if "--qk-finite-policy" in sys.argv:
        emit_qk_finite_policy(load(files["fixtures.py"], "helpers"), sys.argv[-1])
        raise SystemExit(0)
    if "--all-routes" in sys.argv:
        helper = load(files["fixtures.py"], "helpers")
        normal = emit_routes(helper, None)
        full = emit_routes(helper, None, full_chunk=True, include_marker=False)
        Path(sys.argv[-1]).write_text(normal + full)
        raise SystemExit(0)
    C = int(
        next(
            (arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--rows=")),
            "32",
        )
    )
    if "--routes" in sys.argv:
        emit_routes(
            load(files["fixtures.py"], "helpers"),
            sys.argv[-1],
            full_chunk="--full-chunk-routes" in sys.argv,
            ordinary_full="--ordinary-full-chunk-routes" in sys.argv,
            ordinary_pair="--ordinary-paired-full-chunk-routes" in sys.argv,
            ordinary_partial="--ordinary-partial-prefill-routes" in sys.argv,
        )
        raise SystemExit(0)
    if "--h64-donor-routes" in sys.argv or "--h64-donor-routes-gqa4" in sys.argv:
        Path(sys.argv[-1]).write_text(
            emit_donor_routes(
                load(files["fixtures.py"], "helpers"),
                h64=True,
                h64_group=4 if "--h64-donor-routes-gqa4" in sys.argv else 7,
            )
        )
        raise SystemExit(0)
    gqa4_role = "--gqa4-role" in sys.argv[1:-1]
    donor_direct_group = int(
        next(
            (
                arg.split("=", 1)[1]
                for arg in sys.argv
                if arg.startswith("--donor-direct-group=")
            ),
            "0",
        )
    )
    assert donor_direct_group in (0, 4, 6)
    donor_paired = (
        "--donor-padded-kv" in sys.argv[1:-1]
        or "--donor-paired" in sys.argv[1:-1]
        or "--donor-ordinary" in sys.argv[1:-1]
        or donor_direct_group != 0
    )
    if donor_paired:
        assert C in (32, 48)
        GQA = donor_direct_group or 2
        KH = 2 if GQA == 6 else 8
        QH = KH * GQA
        if "--donor-h64" in sys.argv:
            H, GQA, KH = 64, 7, 2
            QH = KH * GQA
            SCALE = f32(1 / math.sqrt(H))
        if "--donor-h64-gqa4" in sys.argv:
            H, GQA, KH = 64, 4, 8
            QH = KH * GQA
            SCALE = f32(1 / math.sqrt(H))
    if gqa4_role:
        H = int(
            next(
                arg.split("=", 1)[1]
                for arg in sys.argv
                if arg.startswith("--head-size=")
            )
        )
        assert H in (64, 128) and C == 32
        GQA, QH = 4, KH * 4
        SCALE = f32(1 / math.sqrt(H))
    emit(
        load(files["fixtures.py"], "helpers"),
        load(files["real_weight_fixtures.py"], "raw"),
        sys.argv[-1],
        precise=("--precision" in sys.argv[1:-1] or "--continuation" in sys.argv[1:-1])
        and not donor_paired,
        continuation="--continuation" in sys.argv[1:-1],
        native_packet="--native-packet" in sys.argv[1:-1],
        gqa4_role=gqa4_role,
        donor_paired=donor_paired,
        donor_direct_group=donor_direct_group,
        donor_ordinary="--donor-ordinary" in sys.argv[1:-1],
        donor_padded_kv="--donor-padded-kv" in sys.argv[1:-1],
        precision_group=int(
            next(
                (
                    a.split("=", 1)[1]
                    for a in sys.argv
                    if a.startswith("--precision-group=")
                ),
                "0",
            )
        ),
        precision_groups=int(
            next(
                (
                    a.split("=", 1)[1]
                    for a in sys.argv
                    if a.startswith("--precision-groups=")
                ),
                "1",
            )
        ),
    )
