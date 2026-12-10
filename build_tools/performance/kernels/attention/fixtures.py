#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent logical/typed anchors for fixed complete attention subjects.

Host reference math never invokes a Loom provider. H256's sparse per-16-key
values avoid pretending to emulate arbitrary WMMA internal accumulation order.
"""

import hashlib
import importlib.util
import math
from pathlib import Path
import struct
import sys


def rounded(value, code="f"):
    return struct.unpack("<" + code, struct.pack("<" + code, value))[0]


F = rounded
H = lambda value: rounded(value, "e")
C = 192
EPS = F(1e-5)
F32_STEP = F(-0.14391157031059265)
H256_STEP = F(-0.50369048118591309)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(values, code):
    return struct.pack("<" + code * len(values), *values)


def normalize_rotate(values, position, rotary, step, gamma):
    # Independent RMS/NEOX mathematics with F32 frequency/phase boundaries.
    inverse = F(
        1 / math.sqrt(F(F(math.fsum(x * x for x in values) / len(values)) + EPS))
    )
    normal = [F(F(x * inverse) * gamma[i]) for i, x in enumerate(values)]
    result = normal[:]
    for i in range(rotary // 2):
        frequency = F(math.exp(F(i * step)))
        phase = F(position * frequency)
        cosine, sine = F(math.cos(phase)), F(math.sin(phase))
        a, b = normal[i], normal[i + rotary // 2]
        result[i] = F(F(a * cosine) - F(b * sine))
        result[i + rotary // 2] = F(F(b * cosine) + F(a * sine))
    return result


def logical_attention(query, keys, values, scale, gate):
    scores = [math.fsum(a * b for a, b in zip(query, k)) * scale for k in keys]
    maximum = max(scores)
    probabilities = [math.exp(s - maximum) for s in scores]
    mass = math.fsum(probabilities)
    return [
        F(math.fsum(p * v[i] for p, v in zip(probabilities, values)) / mass * gate[i])
        for i in range(len(query))
    ]


def half_attention(query, keys, values, gate):
    """Typed block recurrence, independent of target fragment/lane mechanics.

    Q/K are sparse and V has one nonzero per16 keys for nonuniform cases.
    Every16-key PV accumulation therefore has at most one nonzero product;
    no unspecified WMMA sub-product order is assumed by this reference.
    """
    q = [H(F(x * F(1 / 16))) for x in query]
    scores = [F(math.fsum(a * b for a, b in zip(q, k))) for k in keys]
    maximum, mass = -3.4028234663852886e38, 0.0
    accumulator = [0.0] * 256
    full = len(keys) // 64 * 64
    blocks = [(i, 64) for i in range(0, full, 64)]
    blocks += [(i, min(16, len(keys) - i)) for i in range(full, len(keys), 16)]
    for begin, count in blocks:
        current = scores[begin : begin + count]
        next_max = max(maximum, max(current))
        probabilities = [F(math.exp(F(s - next_max))) for s in current]
        rescale = F(math.exp(F(maximum - next_max)))
        mass = F(F(mass * rescale) + F(math.fsum(probabilities)))
        for lane in range(256):
            block = 0.0
            for offset in range(0, count, 16):
                dot = math.fsum(
                    H(probabilities[j]) * values[begin + j][lane]
                    for j in range(offset, min(offset + 16, count))
                )
                block = H(block + dot)
            accumulator[lane] = H(H(accumulator[lane] * H(rescale)) + block)
        maximum = next_max
    return [F(H(a * H(F(1 / mass))) * gate[i]) for i, a in enumerate(accumulator)]


def f32_recipe(active, position, complete):
    rows, qh, kh, width = 17, 16, 8, 128
    mapping = [2, 0, 1]
    tensors = {
        "epoch": ("i", [99] * 12),
        "map": ("i", [99, 99] + mapping + [99] * 3),
        "qraw": ("f", [math.nan] * (rows * qh * width)),
        "kraw": ("f", [math.nan] * (rows * kh * width)),
        "vraw": ("f", [math.nan] * (rows * kh * width)),
        "gamma": ("f", [F(0.125 + (i % 3) / 64) for i in range(width)]),
        "query": ("f", [math.nan] * (rows * qh * width)),
        "key": ("f", [math.nan] * (rows * kh * width)),
        "cache": ("e", [-7.0] * (4 * C * kh * width + 16)),
        "out": ("f", [13.0] * (rows * qh * width)),
    }
    data = {k: v for k, (_, v) in tensors.items()}
    data["epoch"][3:8] = [active, position, 0, 0, 0]
    prepared_q, prepared_k = [0.0] * len(data["query"]), [0.0] * len(data["key"])
    for r in range(active):
        for h in range(qh):
            raw = [F(((r * 3 + h + i) % 11 - 5) / 16) for i in range(width)]
            off = (r * qh + h) * width
            data["qraw"][off : off + width] = raw
            prepared_q[off : off + width] = (
                normalize_rotate(raw, position + r, width, F32_STEP, data["gamma"])
                if complete
                else raw
            )
        for h in range(kh):
            raw = [F(((r + h * 3 + i) % 17 - 8) / 32) for i in range(width)]
            off = (r * kh + h) * width
            data["kraw"][off : off + width] = raw
            data["vraw"][off : off + width] = [
                F((r % 7 - 3) / 8 + h / 32 + (i % 5) / 64) for i in range(width)
            ]
            prepared_k[off : off + width] = (
                normalize_rotate(raw, position + r, width, F32_STEP, data["gamma"])
                if complete
                else raw
            )
    # Prefix/suffix and another layer surround the selected ordinal-one planes.
    key_base, value_base = 8 + 2 * C * kh * width, 8 + 3 * C * kh * width
    logical_keys, logical_values = [], []
    for t in range(C):
        ks, vs = [], []
        for h in range(kh):
            k = [H(((t + h * 3 + i) % 17 - 8) / 64) for i in range(width)]
            v = [H((t % 13 - 6) / 8 + h / 32 + (i % 5) / 64) for i in range(width)]
            if position <= t < position + active:
                off = ((t - position) * kh + h) * width
                k = [H(v0) for v0 in prepared_k[off : off + width]]
                v = [H(v0) for v0 in data["vraw"][off : off + width]]
            ks.append(k)
            vs.append(v)
            physical = mapping[t // 64] * 64 + t % 64
            for base, values in [(key_base, k), (value_base, v)]:
                at = base + (physical * kh + h) * width
                data["cache"][at : at + width] = (
                    values if t < position + active else [math.nan] * width
                )
        logical_keys.append(ks)
        logical_values.append(vs)
    cache_expected = data["cache"][:]
    if complete:
        # Initial appended destinations are poisoned. Publication is inside cut.
        for t in range(position, position + active):
            physical = mapping[t // 64] * 64 + t % 64
            for base in (key_base, value_base):
                at = base + physical * kh * width
                data["cache"][at : at + kh * width] = [math.nan] * (kh * width)
    else:
        data["query"][:] = prepared_q
    expected = {"out": [0.0] * (rows * qh * width)}
    if complete:
        expected.update(query=prepared_q, key=prepared_k, cache=cache_expected)
    for r in range(active):
        for h in range(qh):
            off = (r * qh + h) * width
            expected["out"][off : off + width] = logical_attention(
                prepared_q[off : off + width],
                [k[h // 2] for k in logical_keys[: position + r + 1]],
                [v[h // 2] for v in logical_values[: position + r + 1]],
                F(1 / math.sqrt(width)),
                [1.0] * width,
            )
    return (
        tensors,
        expected,
        [(r * qh * width, (r + 1) * qh * width) for r in range(active)],
        False,
    )


def h256_recipe(family, spans, complete, uniform=False):
    rows, qh, kh, width = (32 if family == "spans" else 17), 8, 2, 256
    size = C * kh * width
    tensors = {
        "epoch": ("i", [-1] * 32),
        "rows": ("q", [0] * 264),
        "qraw": ("f", [math.nan] * (rows * qh * width * 2)),
        "kraw": ("f", [math.nan] * (rows * kh * width)),
        "vraw": ("f", [math.nan] * (rows * kh * width)),
        "gamma": ("f", [0.125] * width),
        "query": ("f", [math.nan] * (rows * qh * width)),
        "gate": ("f", [math.nan] * (rows * qh * width)),
        "cache": ("e", [-7.0] * (4 * size + 128 if family == "spans" else size)),
        "values": ("e", [-7.0] * size if family == "dense" else [7.0] * 8),
        "out": ("f", [13.0] * (rows * qh * width)),
        "logical": ("f", [13.0] * (rows * qh * width)),
    }
    data = {k: v for k, (_, v) in tensors.items()}
    if family == "dense":
        data["epoch"][0:2] = [spans[0][0], spans[0][1]]
    else:
        data["epoch"][0:3] = [max(b + n for n, p, b, r in spans), len(spans), 0]
        for i, (n, p, b, r) in enumerate(spans):
            data["epoch"][3 + 5 * i : 8 + 5 * i] = [n, p, b, r, -1]
        # Real resident-row ABI, maps at byte2048 with logical-capacity stride.
        blob = bytearray(packed(data["rows"], "q"))
        for resident in (0, 1):
            struct.pack_into("<q", blob, resident * 32 + 16, 64 + resident * 4 * size)
            struct.pack_into(
                "<3i",
                blob,
                2048 + resident * 12,
                *([2, 0, 1] if resident == 0 else [1, 2, 0]),
            )
        data["rows"][:] = struct.unpack("<" + "q" * len(data["rows"]), blob)
    pq, pg = data["query"][:], data["gate"][:]
    expected_cache, expected_values = data["cache"][:], data["values"][:]
    out = [0.0 if complete else 13.0] * len(data["out"])
    logical = out[:]
    ranges = []
    for n, position, begin, resident in spans:
        assert 0 <= begin and begin + n <= rows and position + n <= C
        mapping = (
            None if family == "dense" else ([2, 0, 1] if resident == 0 else [1, 2, 0])
        )
        base = 0 if family == "dense" else (192 + resident * 4 * size) // 2
        qrows, grows, newkeys, newvalues = [], [], [], []
        for t in range(n):
            queries, gates = [], []
            for h in range(qh):
                raw = [0.0] * width
                if not uniform:
                    raw[0], raw[96] = F((1 + (h + t) % 3) / 4), F((1 + h % 2) / 2)
                gate = [
                    0.0 if uniform else F(((h + i) % 5 - 2) / 4) for i in range(width)
                ]
                at = ((begin + t) * qh + h) * width * 2
                data["qraw"][at : at + 2 * width] = raw + gate
                q = (
                    normalize_rotate(raw, position + t, 64, H256_STEP, data["gamma"])
                    if complete
                    else [
                        F(v * 16 + (0.003 if i == 96 else 0)) for i, v in enumerate(raw)
                    ]
                )
                g = (
                    [F(1 / (1 + math.exp(-v))) for v in gate]
                    if complete
                    else [
                        1.0 if uniform else F((1 + (h + i) % 4) / 4)
                        for i in range(width)
                    ]
                )
                queries.append(q)
                gates.append(g)
                at = ((begin + t) * qh + h) * width
                pq[at : at + width], pg[at : at + width] = q, g
            qrows.append(queries)
            grows.append(gates)
            ks, vs = [], []
            for h in range(kh):
                raw = [0.0] * width
                if not uniform:
                    raw[0], raw[96] = F((1 + h + t % 2) / 4), F((t % 3 - 1) / 4)
                k = (
                    normalize_rotate(raw, position + t, 64, H256_STEP, data["gamma"])
                    if complete
                    else raw
                )
                # Exactly one nonzero V per16-token group; uniform finalizer
                # anchor has numerator5/16, denominator3, not a power-of-two.
                v = [
                    H((5 + h + i % 4) / 16) if (position + t) % 16 == 0 else 0.0
                    for i in range(width)
                ]
                at = ((begin + t) * kh + h) * width
                data["kraw"][at : at + width], data["vraw"][at : at + width] = raw, v
                ks.append([H(v0) for v0 in k])
                vs.append(v)
            newkeys.append(ks)
            newvalues.append(vs)
        keys, values = [], []
        for t in range(C):
            ks, vs = [], []
            for h in range(kh):
                k = [0.0] * width
                if not uniform:
                    # Maximum changes in both full64 and tail16 blocks.
                    k[0], k[96] = H((t // 16 % 5 - 2) / 2), H((t // 64 + h) / 2)
                v = [
                    H((5 + h + i % 4 + (t // 16) % 3) / 16) if t % 16 == 0 else 0.0
                    for i in range(width)
                ]
                if position <= t < position + n:
                    k, v = newkeys[t - position][h], newvalues[t - position][h]
                ks.append(k)
                vs.append(v)
                physical = t if mapping is None else mapping[t // 64] * 64 + t % 64
                at = base + (physical * kh + h) * width
                kc, vc = expected_cache, expected_values
                vat = at if family == "dense" else at + size
                if family == "spans":
                    vc = expected_cache
                kc[at : at + width] = k if t < position + n else [math.nan] * width
                vc[vat : vat + width] = v if t < position + n else [math.nan] * width
            keys.append(ks)
            values.append(vs)
        for t in range(n):
            ranges.append(((begin + t) * qh * width, (begin + t + 1) * qh * width))
            for h in range(qh):
                end = position + t + 1
                k, v = [z[h // 4] for z in keys[:end]], [
                    z[h // 4] for z in values[:end]
                ]
                a = ((begin + t) * qh + h) * width
                out[a : a + width] = half_attention(qrows[t][h], k, v, grows[t][h])
                logical[a : a + width] = logical_attention(
                    qrows[t][h], k, v, 1 / 16, grows[t][h]
                )
    data["cache"][:] = expected_cache
    data["values"][:] = expected_values
    if complete:
        for n, position, begin, resident in spans:
            mapping = (
                None
                if family == "dense"
                else ([2, 0, 1] if resident == 0 else [1, 2, 0])
            )
            base = 0 if family == "dense" else (192 + resident * 4 * size) // 2
            for t in range(position, position + n):
                physical = t if mapping is None else mapping[t // 64] * 64 + t % 64
                at = base + physical * kh * width
                data["cache"][at : at + kh * width] = [math.nan] * (kh * width)
                dest = data["values"] if family == "dense" else data["cache"]
                vat = at if family == "dense" else at + size
                dest[vat : vat + kh * width] = [math.nan] * (kh * width)
    else:
        data["query"][:], data["gate"][:] = pq, pg
    expected = {"out": out}
    if complete:
        expected.update(query=pq, gate=pg, cache=expected_cache, values=expected_values)
    # Independent logical anchor is a second check on the actual output, not
    # an extra GPU computation inside the measured command.
    data["logical"][:] = logical
    return tensors, expected, ranges, uniform


def emit_case(out, raw, name, family, cut, recipe, blobs):
    tensors, expected, ranges, exact = recipe
    args = list(tensors)
    # Logical golden is an extra immutable scenario operand, not a provider arg.
    provider_args = [a for a in args if a != "logical"]
    symbols = {}
    for key, (code, values) in tensors.items():
        for kind, vals in [("initial", values)] + (
            [("expected", expected[key])] if key in expected else []
        ):
            data = packed(vals, code)
            digest = hashlib.sha256(data).hexdigest()
            if digest not in blobs:
                symbol = f"attention.data{len(blobs)}"
                raw.blob_initializer(out, symbol, [(0, data)])
                blobs[digest] = symbol
            symbols[kind, key] = blobs[digest]
    for stage in ["init", "expected"]:
        out.func(name + "." + stage, args)
        for key in args if stage == "init" else expected:
            symbol = symbols["initial" if stage == "init" else "expected", key]
            out.add(f"  func.call @{symbol}(%{key}):(buffer)")
        out.end()
    sig = ",".join("%" + a + ":buffer" for a in args)
    call = ",".join("%" + a for a in provider_args)
    types = ",".join("buffer" for a in provider_args)
    out.add(
        f"command.def @{name}.actual() launch({sig}) {{\n  command.launch @attention.{family}.{cut}({call}):({types})\n  command.return\n}}"
    )
    out.add(
        f"check.scenario @{name} {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{"
    )
    sizes, dtypes = {}, {"i": "i32", "q": "i64", "f": "f32", "e": "f16"}
    for key, (code, values) in tensors.items():
        typ = dtypes[code]
        count = len(values)
        item = struct.calcsize(code)
        guards = 16 // item
        sizes[key] = (count, typ, guards, item)
        fill = "13.0" if code in "fe" else "99"
        out.add(
            f"    %{key}_owner=check.generate.fill value({fill}):tensor<{count+2*guards}x{typ}>\n    %{key}=check.tensor.view %{key}_owner offset(16):tensor<{count+2*guards}x{typ}> -> tensor<{count}x{typ}>\n    %{key}_prefix=check.tensor.view %{key}_owner offset(0):tensor<{count+2*guards}x{typ}> -> tensor<{guards}x{typ}>\n    %{key}_suffix=check.tensor.view %{key}_owner offset({16+count*item}):tensor<{count+2*guards}x{typ}> -> tensor<{guards}x{typ}>"
        )
    vals = ",".join("%" + a for a in args)
    tensor_types = ",".join(f"tensor<{sizes[a][0]}x{sizes[a][1]}>" for a in args)
    out.add(f"    check.generate<@{name}.init>({vals}):({tensor_types}) -> ()")
    # Views make inactive/gapped output exact even when active values use an
    # approximation. Uniform-score finalizer witnesses are fully bitwise.
    covered = set()
    for a, b in ranges:
        covered.update(range(a, b))
    nout = sizes["out"][0]
    gaps = []
    start = None
    for i in range(nout + 1):
        if i < nout and i not in covered:
            if start is None:
                start = i
        elif start is not None:
            gaps.append((start, i))
            start = None
    for i, (a, b) in enumerate(gaps):
        out.add(
            f"    %gap{i}=check.tensor.view %out offset({a*4}):tensor<{nout}xf32> -> tensor<{b-a}xf32>"
        )
    stable = []
    for key in expected:
        code, initial = tensors[key]
        target = expected[key]
        if key == "out":
            continue
        count, typ, guards, item = sizes[key]
        begin = None
        for i in range(count + 1):
            same = i < count and packed([initial[i]], code) == packed([target[i]], code)
            if same and begin is None:
                begin = i
            if not same and begin is not None:
                # A contiguous immutable view keeps state/other layers/poison
                # bitwise, independent of mutable numerical tolerances.
                stable.append((key, begin, i, typ))
                begin = None
    if "cache" in expected:
        # F32 -> F16 V publication is an exact cast of dyadic authored values.
        # Check entire V planes, including untouched/future poison, bitwise.
        if family == "f32":
            stable.append(("cache", 8 + 3 * C * 1024, 8 + 4 * C * 1024, "f16"))
            active = tensors["epoch"][1][3]
            for key, width in [("query", 2048), ("key", 1024)]:
                if active < 17:
                    stable.append((key, active * width, 17 * width, "f32"))
        elif family == "spans":
            size = C * 512
            for resident in (0, 1):
                a = 96 + (2 * resident + 1) * size
                stable.append(("cache", a, a + size, "f16"))
    for i, (key, a, b, typ) in enumerate(stable):
        count, _, _, item = sizes[key]
        out.add(
            f"    %stable{i}=check.tensor.view %{key} offset({a*item}):tensor<{count}x{typ}> -> tensor<{b-a}x{typ}>"
        )
    out.add(
        f"    check.compare<@{name}.actual,@{name}.expected>({vals}):({tensor_types}) -> () {{"
    )
    for key, (count, typ, guards, item) in sizes.items():
        # Cache publication is compared numerically at original .002 only for
        # new F16 key values; every untouched byte is checked separately below.
        approximate = (
            key in expected
            and key in ("query", "key", "gate", "out", "cache")
            and not (exact and key == "out")
        )
        if approximate:
            tol = 1e-5 if family == "f32" and key == "out" else 0.002
            out.add(
                f"      check.expect.approximate actual(%{key}) expected(%{key}) atol({tol}) rtol({0.0 if tol==1e-5 else 0.002}) nan(same):tensor<{count}x{typ}>,tensor<{count}x{typ}>"
            )
        else:
            out.add(
                f"      check.expect.bitwise actual(%{key}) expected(%{key}):tensor<{count}x{typ}>"
            )
        for guard in ["prefix", "suffix"]:
            out.add(
                f"      check.expect.bitwise actual(%{key}_{guard}) expected(%{key}_{guard}):tensor<{guards}x{typ}>"
            )
    for i, (key, a, b, typ) in enumerate(stable):
        out.add(
            f"      check.expect.bitwise actual(%stable{i}) expected(%stable{i}):tensor<{b-a}x{typ}>"
        )
    if "logical" in tensors:
        out.add(
            f"      check.expect.approximate actual(%out) expected(%logical) atol(0.002) rtol(0.002) nan(same):tensor<{nout}xf32>,tensor<{nout}xf32>"
        )
    for i, (a, b) in enumerate(gaps):
        out.add(
            f"      check.expect.bitwise actual(%gap{i}) expected(%gap{i}):tensor<{b-a}xf32>"
        )
    out.add("    }\n  }\n  check.return\n}")
    if cut != "complete_twice":
        out.add(f"check.benchmark<@{name}> @bench_{name}")


def generate(helper_path, raw_path, family):
    h, raw = load(helper_path, "attention_emit"), load(raw_path, "attention_blob")
    out, blobs = h.Emit(), {}
    provider_args = (
        "epoch map qraw kraw vraw gamma query key cache out"
        if family == "f32"
        else "epoch rows qraw kraw vraw gamma query gate cache values out"
    ).split()
    signature = ",".join("%" + a + ":buffer" for a in provider_args)
    for cut in ["prepared", "complete", "complete_twice"]:
        out.add(f"command.decl @attention.{family}.{cut}() launch({signature})")
    if family == "f32":
        cases = [
            (1, 0),
            (1, 62),
            (3, 63),
            (1, 64),
            (1, 126),
            (1, 127),
            (1, 128),
            (17, 175),
        ]
        for active, position in cases:
            for cut in (
                ["prepared", "complete", "complete_twice"]
                if (active, position) in [(1, 0), (3, 63), (17, 175)]
                else ["prepared"]
            ):
                name = f"attention_f32_a{active}_p{position}_{cut}"
                emit_case(
                    out,
                    raw,
                    name,
                    family,
                    cut,
                    f32_recipe(active, position, cut != "prepared"),
                    blobs,
                )
    else:
        cases = [
            [(1, 0, 0 if family == "dense" else 1, 0)],
            [(3, 63, 0 if family == "dense" else 2, 1 if family == "spans" else 0)],
            [(17, 127, 0 if family == "dense" else 1, 0)],
            [(1, 190, 0 if family == "dense" else 3, 0)],
        ]
        if family == "spans":
            cases.append([(3, 63, 1, 1), (2, 127, 8, 0)])
        # Exact count3 reciprocal/product witness, with no query/key dependence.
        cases.append([(3, 0, 0 if family == "dense" else 1, 0)])
        for i, spans in enumerate(cases):
            uniform = i == len(cases) - 1
            for cut in ["prepared", "complete", "complete_twice"]:
                name = f"attention_{family}_case{i}_{cut}"
                emit_case(
                    out,
                    raw,
                    name,
                    family,
                    cut,
                    h256_recipe(family, spans, cut != "prepared", uniform),
                    blobs,
                )
    return "".join(out.lines)


if __name__ == "__main__":
    Path(sys.argv[-1]).write_text(generate(sys.argv[1], sys.argv[2], sys.argv[3]))
