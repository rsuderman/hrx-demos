#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Synthetic low-rank composition witnesses; never model payloads or GPU goldens."""

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

C, D, L, H, CAP, BASE, MAP = 17, 2560, 62, 40, 128, 1284, 2048
WIDTHS = dict(
    qa=768,
    qn=768,
    qb=3840,
    ka=288,
    latent=256,
    kn=256,
    kb=5120,
    query=5120,
    key=5120,
    value=5120,
    attended=5120,
    compact=2560,
    projected=2560,
)
PHYSICAL = {n: 64 if n in ("qa", "qb", "kb", "projected") else C for n in WIDTHS}
ROLES = {
    "qa": ("attn_q_a.weight", 2560, 768),
    "qb": ("attn_q_b.weight", 768, 3840),
    "ka": ("attn_kv_a_mqa.weight", 2560, 288),
    "kb": ("attn_kv_b.weight", 256, 5120),
    "o": ("attn_output.weight", 2560, 2560),
}
EPS = struct.unpack("<f", struct.pack("<f", 1e-5))[0]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def helpers(paths):
    paths = [Path(p) for p in paths]
    find = lambda name, part=None: next(
        p for p in paths if p.name == name and (not part or part in str(p))
    )
    sys.path.insert(0, str(find("fixtures.py", "/matrix/").parent))
    prep = load(find("preparation_subjects_fixtures.py"), "latent_scenario")
    matrix = load(find("fixtures.py", "/matrix/"), "fixtures")
    sys.modules["fixtures"] = matrix
    gold = load(find("goldens.py"), "latent_goldens")
    canonical = load(find("wide_q6_fixtures.py"), "latent_canonical")
    wire = load(find("fixtures.py", "/routed/"), "latent_wire")
    raw = load(find("real_weight_fixtures.py"), "latent_chunks")
    return prep, matrix, gold, canonical, wire, raw


def configuration(prep):
    s = prep.fixture_config(tokens=C, outputs=5120, groups=C * 20)
    for key, value, kind in [
        ("loomify.serving.token_capacity", C, "index"),
        ("loomify.model.hidden_size", D, "index"),
        ("loomify.model.layer_count", L, "index"),
        ("loomify.model.rms_epsilon", EPS, "f32"),
        ("loomify.model.rope_log_step", F(-2 * math.log(10000) / 32), "f32"),
        ("loomify.model.attention_scale", F(1 / math.sqrt(96)), "f32"),
        ("loomify.model.query_heads", 40, "index"),
        ("loomify.model.q_lora_rank", 768, "index"),
        ("loomify.model.kv_lora_rank", 256, "index"),
        ("loomify.model.qk_nope_head_dim", 64, "index"),
        ("loomify.model.qk_rope_head_dim", 32, "index"),
        ("loomify.model.value_head_size", 64, "index"),
        ("llm.decoder.layer_residual_scale", F(F(1.4) / F(math.sqrt(62))), "f32"),
        ("loomify.attention.cache_capacity", CAP, "index"),
        ("loomify.attention.pool_capacity", CAP, "index"),
        ("loomify.attention.cache_base", BASE, "offset"),
        ("loomify.attention.map_origin", MAP, "offset"),
    ]:
        s += f"config.def @{key} = {value} : {kind}\n"
    s += (
        "func.def public pure inline @loomify.config.minicpm3_attention(%layer:index) -> ("
        + ",".join(["index"] * 10)
        + ") {\n"
    )
    args = []
    for role, (_, k, n) in ROLES.items():
        s += f" %t_{role} = index.constant 12 : index\n %b_{role} = index.constant {k*n//256*144} : index\n"
        args += ["%t_" + role, "%b_" + role]
    return (
        s
        + " func.return "
        + ",".join(args)
        + " : "
        + ",".join(["index"] * 10)
        + "\n}\n"
    )


F = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
HALF = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]


BUDGETS = {n: (0.0001, 0.0005) for n in WIDTHS}
BUDGETS.update(
    {
        n: (0.001, 0.003)
        for n in ("attended", "compact", "projected", "residual", "cache")
    }
)
CACHE_BYTES = BASE + L * 2 * CAP * H * 128 * 2


def seed(position):
    return [
        F(
            0.02 * math.sin(i * 0.17 + position * 0.13)
            + 0.003 * ((i + position) % 5 - 2)
            + 0.0001
        )
        for i in range(D)
    ]


def gamma(n, small=False):
    return [F((0.125 if small else 1) * (1 + (i % 7) / 32)) for i in range(n)]


def factor():
    return [F(1 + i / 8) for i in range(16)]


def sparse_weights(w, m):
    rows = {
        "qa": [0, 127, 255, 256, 383, 511, 512, 639, 767],
        "qb": [h * 96 + j for h in range(H) for j in (0, 63, 64, 80, 95)],
        "ka": [0, 63, 127, 128, 191, 255] + list(range(256, 288)),
        "kb": [h * 128 + j for h in range(H) for j in (0, 63, 64, 127)],
        "o": [0, 127, 255, 1023, 2559],
    }
    result = {}
    for role, (_, k, n) in ROLES.items():
        entries = []
        for ordinal, row in enumerate(rows[role]):
            block = (ordinal * 3 + row // 64) % (k // 256)
            packet = w.packet(12, ordinal % 2, row, block, down=True)
            logical = [
                w.F(
                    w.decode(packet, 12, j)[0] * w.decode(packet, 12, j)[1]
                    - w.decode(packet, 12, j)[2]
                )
                for j in range(256)
            ]
            staged = [m.stage_weight(packet, 12, j) for j in range(256)]
            entries.append(
                dict(
                    row=row,
                    block=block,
                    wire=packet,
                    logical=logical,
                    staged=staged,
                    groups=[
                        (
                            [
                                w.decode(packet, 12, j)[0]
                                for j in range(begin, begin + 32)
                            ],
                            *w.decode(packet, 12, begin)[1:],
                        )
                        for begin in range(0, 256, 32)
                    ],
                )
            )
        result[role] = entries
    return result


def project(source, role, weights, m, g, q, canonical=False, bypass=False):
    _, k, n = ROLES[role]
    result = [0.0] * n
    values = (
        (list(source) if bypass else q.canonical(m, source))
        if canonical
        else g.prepare(source)[0]
    )
    inverse = 1.0 if canonical else g.prepare(source)[2]
    for entry in weights[role]:
        start = entry["block"] * 256
        coeff = entry["logical"] if canonical else entry["staged"]
        if canonical and not bypass:
            parts = []
            for group, (codes4, d4, minimum4) in enumerate(entry["groups"]):
                begin = start + group * 32
                d = F(max(map(abs, source[begin : begin + 32])) / 127)
                d8 = HALF(d)
                codes8 = [
                    round(x / d8) if d8 else 0 for x in values[begin : begin + 32]
                ]
                stored_sum = HALF(F(sum(codes8) * d))
                main = F(F(d8 * d4) * sum(a * b for a, b in zip(codes8, codes4)))
                correction = F(minimum4 * stored_sum)
                parts.append(F(main - correction))
            result[entry["row"]] = F(math.fsum(parts))
        else:
            result[entry["row"]] = F(
                F(
                    math.fsum(
                        float(x) * a for x, a in zip(values[start : start + 256], coeff)
                    )
                )
                * inverse
            )
    return result


def rotary(values, position, m, factors=None):
    result = list(values)
    step = F(-2 * math.log(10000) / 32)
    for i, f in enumerate(factor() if factors is None else factors):
        angle = F(F(position * F(math.exp(F(i * step)))) / f)
        co, si = math.cos(angle), math.sin(angle)
        result[i] = F(values[i] * co - values[i + 16] * si)
        result[i + 16] = F(values[i + 16] * co + values[i] * si)
    return result


def stages(position, active, weights, m, g, q):
    data = {n: [] for n in WIDTHS}
    residual = []
    normalized = []
    for r in range(active):
        original = seed(position + r)
        n = g.rms(original, gamma(D), EPS)
        normalized.append(n)
        qa = project(n, "qa", weights, m, g, q)
        qn = g.rms(qa, gamma(768, True), EPS)
        qb = project(qn, "qb", weights, m, g, q)
        ka = project(n, "ka", weights, m, g, q, True)
        lat = ka[:256]
        kn = g.rms(lat, gamma(256, True), EPS)
        kb = project(kn, "kb", weights, m, g, q)
        query = []
        key = []
        value = []
        rot = rotary(ka[256:], position + r, m)
        for h in range(H):
            query += (
                qb[h * 96 : h * 96 + 64]
                + rotary(qb[h * 96 + 64 : h * 96 + 96], position + r, m)
                + [0.0] * 32
            )
            key += kb[h * 128 : h * 128 + 64] + rot + [0.0] * 32
            value += kb[h * 128 + 64 : h * 128 + 128] + [0.0] * 64
        row = dict(
            qa=qa,
            qn=qn,
            qb=qb,
            ka=ka,
            latent=lat,
            kn=kn,
            kb=kb,
            query=query,
            key=key,
            value=value,
        )
        for name, vals in row.items():
            data[name].extend(vals)
    return data, normalized


def history(position, weights, m, g, q):
    result = {}
    prior = stages(63, 3, weights, m, g, q)[0] if position > 63 else None
    for t in range(position):
        for plane, name in enumerate(("key", "value")):
            if t >= 63:
                vals = prior[name][(t - 63) * 5120 : (t - 62) * 5120]
            else:
                vals = [
                    F(
                        0.05 * math.sin(t * 0.17 + h * 0.11 + j * 0.03)
                        + 0.02 * ((j + t) % 5 - 2)
                    )
                    for h in range(H)
                    for j in range(128)
                ]
            result[t, plane] = [HALF(x) for x in vals]
    return result


def cache_offset(position, plane):
    physical = (1 - position // 64) * 64 + position % 64
    return BASE + (plane * CAP + physical) * H * 128 * 2


def attend(data, prior, position, active, weights, m, g, q, scale=None):
    cache = dict(prior)
    for r in range(active):
        for plane, name in enumerate(("key", "value")):
            cache[position + r, plane] = [
                HALF(x) for x in data[name][r * 5120 : (r + 1) * 5120]
            ]
    for r in range(active):
        out = []
        for h in range(H):
            query = data["query"][r * 5120 + h * 128 : r * 5120 + (h + 1) * 128]
            scores = [
                F(
                    math.fsum(
                        x * y
                        for x, y in zip(query[:96], cache[t, 0][h * 128 : h * 128 + 96])
                    )
                    * (F(1 / math.sqrt(96)) if scale is None else scale)
                )
                for t in range(position + r + 1)
            ]
            mx = max(scores)
            prob = [math.exp(x - mx) for x in scores]
            den = math.fsum(prob)
            prob = [x / den for x in prob]
            out += [
                F(math.fsum(a * cache[t, 1][h * 128 + j] for t, a in enumerate(prob)))
                for j in range(128)
            ]
        compact = [out[h * 128 + j] for h in range(H) for j in range(64)]
        projected = project(compact, "o", weights, m, g, q)
        scaled = [F(x * F(F(1.4) / F(math.sqrt(62)))) for x in projected]
        data["attended"].extend(out)
        data["compact"].extend(compact)
        data["projected"].extend(scaled)
        data.setdefault("residual", []).extend(
            [F(x + y) for x, y in zip(seed(position + r), scaled)]
        )
    return cache


def binding(paths, cut, weights):
    path = next(
        Path(p) for p in paths if Path(p).name == f"composition_{cut}_bindings.tsv"
    )
    root = next(
        Path(p) for p in paths if Path(p).name == f"composition_{cut}_roots.txt"
    ).read_text()
    import re

    match = re.fullmatch(r"ROOT 0 length=(\d+) alignment=(\d+)\n", root)
    assert match, root
    length = int(match[1])
    bindings = []
    chunks = []
    ranges = []
    for line in path.read_text().splitlines():
        name, offset, size, bank = line.split("\t")
        offset, size, bank = map(int, (offset, size, bank))
        assert bank == 0 and offset + size <= length
        assert all(
            offset + b <= a or a + c <= offset for a, c in ranges for b in [size]
        )
        ranges.append((offset, size))
        bindings.append(dict(name=name, offset=offset, bytes=size))
        if name == "rope_factors_short.weight":
            payload = struct.pack("<16f", *factor())
            assert size == len(payload)
            chunks.append((offset, payload))
            continue
        suffix = name.removeprefix("blk.0.")
        assert suffix != name
        norm = {
            "attn_norm.weight": gamma(D),
            "attn_q_a_norm.weight": gamma(768, True),
            "attn_kv_a_norm.weight": gamma(256, True),
        }
        if suffix in norm:
            payload = struct.pack("<" + "f" * len(norm[suffix]), *norm[suffix])
            assert size == len(payload)
            chunks.append((offset, payload))
            continue
        role = next(k for k, (key, _, _) in ROLES.items() if key == suffix)
        _, k, n = ROLES[role]
        assert size == k * n // 256 * 144
        for entry in weights[role]:
            chunks.append(
                (
                    offset + entry["row"] * (k // 256 * 144) + entry["block"] * 144,
                    entry["wire"],
                )
            )
    expected = {
        "blk.0." + ROLES[n][0] for n in ROLES if cut != "lowrank" or n != "o"
    } | {
        "blk.0.attn_norm.weight",
        "blk.0.attn_q_a_norm.weight",
        "blk.0.attn_kv_a_norm.weight",
        "rope_factors_short.weight",
    }
    assert {b["name"] for b in bindings} == expected
    return length, chunks, bindings


def extra_checks(text, buffers, active, position, cache_written):
    sizes = {r: (k, n) for r, k, n, _ in buffers}
    definitions = ""
    expectations = ""
    idx = 0

    def exact(role, offset, bytes):
        nonlocal definitions, expectations, idx
        if not bytes:
            return
        kind, n = sizes[role]
        ident = f"latent_exact_{idx}"
        idx += 1
        definitions += f"    %{ident} = check.tensor.view %{role} offset({offset}) : tensor<{n}x{kind}> -> tensor<{bytes}xi8>\n"
        expectations += f"      check.expect.bitwise actual(%{ident}) expected(%{ident}) : tensor<{bytes}xi8>\n"

    if "cache" in sizes:
        spans = (
            sorted(
                (cache_offset(position + r, plane), 10240)
                for r in range(active)
                for plane in (0, 1)
            )
            if cache_written
            else []
        )
        cursor = 0
        for at, n in spans:
            exact("cache", cursor, at - cursor)
            cursor = at + n
        exact("cache", cursor, CACHE_BYTES - cursor)
        for r in range(active):
            for plane, begin in [(0, 96), (1, 64)]:
                for h in range(H):
                    exact(
                        "cache",
                        cache_offset(position + r, plane) + (h * 128 + begin) * 2,
                        (128 - begin) * 2,
                    )
    for role, start in [("query", 96), ("key", 96), ("value", 64)]:
        if role in sizes:
            for r in range(active):
                for h in range(H):
                    exact(role, (r * 5120 + h * 128 + start) * 4, (128 - start) * 4)
    for role in WIDTHS:
        if role in sizes:
            kind, n = sizes[role]
            at = active * WIDTHS[role]
            count = n - at
            if count:
                ident = f"latent_zero_{idx}"
                idx += 1
                definitions += f"    %{ident} = check.tensor.view %{role} offset({at*4}) : tensor<{n}xf32> -> tensor<{count}xf32>\n"
                # Source nsz contracts define numeric zero independent of sign.
                expectations += f"      check.expect.approximate actual(%{ident}) expected(%{ident}) atol(0.0) rtol(0.0) nan(same) : tensor<{count}xf32>,tensor<{count}xf32>\n"
    if "residual" in sizes:
        exact("residual", active * D * 4, (C - active) * D * 4)
    return text.replace(
        "    check.compare<", definitions + "    check.compare<", 1
    ).replace(
        "    }\n  }\n  check.return", expectations + "    }\n  }\n  check.return", 1
    )


def checks(p, m, g, q, w, raw, paths):
    weights = sparse_weights(w, m)
    out = w.Emit()
    layouts = {}
    bank_lengths = {}
    for cut in ["lowrank", "complete", "seams"]:
        length, chunks, bindings = binding(paths, cut, weights)
        bank_lengths[cut] = length
        layouts[cut] = bindings
        raw.blob_initializer(out, "latent.parameters." + cut, chunks)
    prefix = "".join(out.lines)
    # Quantized-vs-staged KV-a sensitivity is checked before any hardware run.
    sample = g.rms(seed(63), gamma(D), EPS)
    canonical = project(sample, "ka", weights, m, g, q, True)
    bypass = project(sample, "ka", weights, m, g, q, True, True)
    sensitivity = {
        "kv_a_bypass_quantization_max_abs": max(
            abs(a - b) for a, b in zip(canonical, bypass)
        )
    }
    reconstructed = [0.0] * 288
    qvalues = q.canonical(m, sample)
    for entry in weights["ka"]:
        begin = entry["block"] * 256
        reconstructed[entry["row"]] = F(
            math.fsum(
                x * a for x, a in zip(qvalues[begin : begin + 256], entry["logical"])
            )
        )
    metadata_difference = max(abs(a - b) for a, b in zip(canonical, reconstructed))
    assert metadata_difference > 1e-6
    sensitivity["q4_separate_sum_metadata"] = {
        "max_abs_difference_from_reconstructed_dot": metadata_difference,
        "minimum_correction": "minimum*half(F32(sum(codes)*F32(scale)))",
        "limit": "small metadata difference is recorded, not claimed outside the stage error budget",
    }
    probe, _ = stages(63, 3, weights, m, g, q)
    prior_probe = history(63, weights, m, g, q)
    attend(probe, prior_probe, 63, 3, weights, m, g, q)

    def fault(name, role, actual, expected):
        a, r = BUDGETS[role]
        errors = [abs(x - y) for x, y in zip(actual, expected)]
        count = sum(e > a + r * abs(y) for e, y in zip(errors, expected))
        assert count, (name, max(errors))
        sensitivity[name] = dict(
            role=role, max_abs=max(errors), outside_budget=count, budget=[a, r]
        )

    fault("kv_a_bypass_quantization", "ka", bypass, canonical)
    expected = []
    no_rope = []
    no_factors = []
    for row in range(3):
        for head in range(H):
            source = probe["qb"][
                row * 3840 + head * 96 + 64 : row * 3840 + head * 96 + 96
            ]
            expected += probe["query"][
                row * 5120 + head * 128 + 64 : row * 5120 + head * 128 + 96
            ]
            no_rope += source
            no_factors += rotary(source, 63 + row, m, [1.0] * 16)
    fault("omitted_rotary", "query", no_rope, expected)
    fault("omitted_factors", "query", no_factors, expected)
    wrongcompact = [
        probe["attended"][row * 5120 + j] for row in range(3) for j in range(2560)
    ]
    fault("physical128_treated_as_compact64", "compact", wrongcompact, probe["compact"])
    wrongscale, _ = stages(63, 3, weights, m, g, q)
    attend(wrongscale, prior_probe, 63, 3, weights, m, g, q, F(1 / math.sqrt(128)))
    fault(
        "scale_uses_physical128", "attended", wrongscale["attended"], probe["attended"]
    )
    wrongpage, _ = stages(63, 3, weights, m, g, q)
    badprior = {
        (t, plane): prior_probe.get((t ^ 64, plane), [0.125] * 5120)
        for t, plane in prior_probe
    }
    attend(wrongpage, badprior, 63, 3, weights, m, g, q)
    fault(
        "ignored_swapped_page_map", "attended", wrongpage["attended"], probe["attended"]
    )
    body = []
    inventory = []
    declared = set()
    for cut, active, position in [
        (c, n, pos)
        for n, pos in [(3, 63), (1, 66)]
        for c in ["lowrank", "attention", "complete"]
    ] + [("seams", 3, 63), ("complete", 0, 63), ("complete", 18, 63)]:
        live = active if 0 < active <= C else 0
        name = f"latent_{cut}_c17_a{active}_p{position}"
        data, normalized = stages(position, live, weights, m, g, q)
        prior = history(position, weights, m, g, q)
        after = (
            attend(data, prior, position, live, weights, m, g, q)
            if live
            else dict(prior)
        )
        initializers = ""
        expected = ""
        local = w.Emit()
        parameters = (
            [] if cut == "attention" else [("parameters", "i8", bank_lengths[cut], 0)]
        )
        buffers = parameters
        inputs = {}
        outputs = {}
        approx = []
        if parameters:
            initializers += (
                f"  func.call @latent.parameters.{cut}(%parameters) : (buffer)\n"
            )
        epoch = bytearray([90]) * 40
        struct.pack_into("<3i", epoch, 0, 1, 1, 1)
        struct.pack_into("<5i", epoch, 12, active, position, 0, 0, 0)
        buffers += [("epoch", "i32", 10, -19)]
        inputs["epoch"] = bytes(epoch)
        seeds = [
            v
            for r in range(C)
            for v in (seed(position + r) if r < live else [math.nan] * D)
        ]
        if cut == "complete":
            buffers += [
                ("seed", "f32", C * D, -777.0),
                ("reset_count", "i32", 3, -19),
                ("residual", "f32", C * D, -991.0),
            ]
            inputs.update(
                seed=p.bytes_of(seeds, "f"), reset_count=p.bytes_of([C, 0, 0], "i")
            )
            outputs["residual"] = p.bytes_of(
                data.get("residual", []) + seeds[live * D :], "f"
            )
            approx.append("residual")
        elif cut in ["seams", "lowrank"]:
            buffers += [("residual", "f32", C * D, -991.0)]
            inputs["residual"] = p.bytes_of(seeds, "f")
            if cut == "seams":
                outputs["residual"] = p.bytes_of(
                    data["residual"] + seeds[live * D :], "f"
                )
                approx.append("residual")
        cached = cut in ["complete", "seams", "attention"]
        if cached:
            page = bytearray([83]) * (MAP + 8)
            struct.pack_into("<2i", page, MAP, 1, 0)
            buffers += [
                ("map", "i32", (MAP + 8) // 4, -19),
                ("cache", "f16", CACHE_BYTES // 2, 0.125),
            ]
            inputs["map"] = bytes(page)
            approx.append("cache")
            chunks = [
                (cache_offset(t, plane), p.bytes_of(vals, "e"))
                for (t, plane), vals in prior.items()
            ]
            raw.blob_initializer(local, name + ".cache_before", chunks)
            initializers += f"  func.call @{name}.cache_before(%cache) : (buffer)\n"
            chunks = [
                (cache_offset(t, plane), p.bytes_of(after[t, plane], "e"))
                for t in range(position, position + live)
                for plane in [0, 1]
            ]
            raw.blob_initializer(local, name + ".cache_after", chunks)
            expected += f"  func.call @{name}.cache_after(%cache) : (buffer)\n"
        if cut in ["lowrank", "seams"]:
            roles = list(WIDTHS) if cut == "seams" else list(WIDTHS)[:10]
        elif cut == "attention":
            roles = ["query", "key", "value", "attended", "compact"]
        else:
            roles = []
        for role in roles:
            size = PHYSICAL[role] * WIDTHS[role]
            buffers.append((role, "f32", size, -991.0))
            vals = data[role] + [0.0] * (size - len(data[role]))
            if cut == "attention" and role in ["query", "key", "value"]:
                inputs[role] = p.bytes_of(vals, "f")
            else:
                outputs[role] = p.bytes_of(vals, "f")
                approx.append(role)
        target = {
            "seams": "validated.minicpm3.seams0",
            "lowrank": "subject.minicpm3.lowrank",
            "attention": "subject.minicpm3.attention",
            "complete": "subject.minicpm3.complete",
        }[cut]
        order = {
            "lowrank": ["parameters", "residual", "epoch", *list(WIDTHS)[:10]],
            "seams": ["parameters", "residual", "epoch", "map", "cache", *WIDTHS],
            "attention": [
                "epoch",
                "map",
                "cache",
                "query",
                "key",
                "value",
                "attended",
                "compact",
            ],
            "complete": [
                "parameters",
                "seed",
                "reset_count",
                "residual",
                "epoch",
                "map",
                "cache",
            ],
        }[cut]
        declaration = (
            "command.decl @"
            + target
            + "() launch("
            + ",".join("%" + r + ":buffer" for r in order)
            + ")\n"
        )
        command = (
            "  command.launch @"
            + target
            + "("
            + ",".join("%" + r for r in order)
            + ") : ("
            + ",".join(["buffer"] * len(order))
            + ")\n"
        )
        text = p.scenario(
            name,
            buffers,
            inputs,
            outputs,
            command,
            approximate=approx,
            tolerances=BUDGETS,
            initializers=initializers,
        )
        text = text.replace(
            f"func.def @{name}.expected(", f"func.def @{name}.expected(", 1
        )
        expected_open = (
            f"func.def @{name}.expected("
            + ",".join(f"%{r}:buffer" for r, _, _, _ in buffers)
            + ") {\n"
        )
        assert expected_open in text
        text = text.replace(expected_open, expected_open + expected, 1)
        text = extra_checks(text, buffers, live, position, cached)
        if target in declared:
            declaration = ""
        declared.add(target)
        body.append(declaration + "".join(local.lines) + text)
        if active == 3 and cut != "seams":
            for suffix in ["", "_control"]:
                body.append(f"check.benchmark<@{name}> @bench_{name}{suffix}\n")
        inventory.append(
            dict(
                name=name,
                cut=cut,
                active=active,
                position=position,
                guarded_owner_bytes=sum(
                    n * {"i8": 1, "i32": 4, "f32": 4, "f16": 2}[k] + 32
                    for _, k, n, _ in buffers
                ),
                buffers=[dict(role=r, kind=k, elements=n) for r, k, n, _ in buffers],
            )
        )
    # Unambiguous sparse logical channels distinguish the unequal head roles.
    sensitivity["stage_max_abs"] = {n: max(map(abs, xs)) for n, xs in probe.items()}
    evidence = dict(
        status="materialized",
        synthetic=True,
        layouts=layouts,
        inventory=inventory,
        budgets=BUDGETS,
        sensitivity=sensitivity,
        physical_ceiling_bytes=12 * 1024**3,
        host_headroom_bytes=16 * 1024**3,
        defined_state="exact untouched cache/guards/padded lanes; scalar complete residual+all13seams",
        claim="no model or reference-parity qualification",
    )
    return prefix + "".join(body), evidence


def main():
    mode, destination, *paths = sys.argv[1:]
    p, m, g, q, w, raw = helpers(paths)
    if mode == "config":
        Path(destination).write_text(configuration(p))
        return
    text, evidence = checks(p, m, g, q, w, raw, paths)
    Path(destination).write_text(text)
    Path(destination).with_name("composition_cpu.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
