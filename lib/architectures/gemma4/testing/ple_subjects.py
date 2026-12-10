#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent synthetic PLE composition at selected actual role geometries."""

import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys

PROFILES = {"e2_c1": (1536, 35, 1), "e2_c17": (1536, 35, 17), "e4_c17": (2560, 42, 17)}
P, V = 256, 262144
F = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]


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
    sys.path.insert(0, str(find("preparation_subjects_fixtures.py").parent))
    prep = load(find("preparation_subjects_fixtures.py"), "ple_scenario")
    matrix = load(find("fixtures.py", "/matrix/"), "fixtures")
    sys.modules["fixtures"] = matrix
    gold = load(find("goldens.py"), "ple_scalar_goldens")
    wire = load(find("fixtures.py", "/routed/"), "ple_wire")
    raw = load(find("real_weight_fixtures.py"), "ple_chunks")
    return prep, matrix, gold, wire, raw


def config(profile, prep):
    E, L, C = PROFILES[profile]
    D = L * P
    s = prep.fixture_config(tokens=C, outputs=D, groups=C * (E // 128))
    for key, value, kind in [
        ("loomify.serving.token_capacity", C, "index"),
        ("loomify.model.hidden_size", E, "index"),
        ("loomify.model.vocabulary_size", V, "index"),
        ("loomify.model.layer_count", L, "index"),
        ("gemma4.model.layer_input_width", P, "index"),
        ("gemma4.model.layer_input_projection_tag", 30, "index"),
        ("gemma4.model.layer_input_projection_bytes", E * D * 2, "index"),
        ("gemma4.model.layer_input_embedding_tag", 13, "index"),
        ("gemma4.model.layer_input_embedding_bytes", V * L * 176, "index"),
        ("gemma4.model.layer_input_model_scale", F(1 / math.sqrt(E)), "f32"),
        ("gemma4.model.layer_input_embedding_scale", 16.0, "f32"),
        ("gemma4.model.layer_input_combine_scale", F(1 / math.sqrt(2)), "f32"),
        ("loomify.model.rms_epsilon", F(1e-6), "f32"),
    ]:
        s += f"config.def @{key} = {value} : {kind}\n"
    s += "func.def public pure inline @loomify.config.layer_ple(%layer:index) -> (index,index,index,index) {\n %tag=index.constant 0:index\n"
    s += f" %bytes=index.constant {E*P*4}:index\n func.return %tag,%tag,%bytes,%bytes : index,index,index,index\n}}\n"
    return s


ROOTS = {
    "prepare": "validated.gemma4.ple_prepare",
    "first": "validated.gemma4.ple_inject0",
    "last": "validated.gemma4.ple_last",
    "inject": "subject.gemma4.ple_inject",
    "complete": "subject.gemma4.ple_complete",
    "observe_prepare": "subject.gemma4.ple_observe_prepare",
    "observe_inject": "subject.gemma4.ple_observe_inject",
}
LAYERS = lambda L: (0, L // 2, L - 1)
IDS = (5, 129, V - 2)
BUDGETS = {
    "ple": (1e-5, 1e-4),
    "projected": (1e-5, 1e-4),
    "gate": (1e-5, 1e-4),
    "slice": (1e-5, 1e-4),
    "active": (1e-5, 1e-4),
    "post": (1e-5, 1e-4),
    "residual": (1e-3, 3e-3),
}


def seed(E, row):
    values = [F(((i * 7 + row * 11) % 31 - 15) / 1024) for i in range(E)]
    for i, x in zip(
        (0, E // 2, E - 2, E - 1),
        (0.3333740234375, -0.7142857313156128, 1.00390625, -0.333251953125),
    ):
        values[i] = F(x * F(1 + row / 8))
    return values


def gamma(n, layer=0):
    return [F(0.5 + (i % 13) / 32 + layer / 256) for i in range(n)]


def scale(layer):
    return F(0.625 + layer / 128)


def sparse(E, L, w):
    D = L * P
    specs = {}
    matrices = {}
    embeddings = {}
    rows = {}
    for layer in range(L):
        for j, lane in enumerate((0, 127, 255)):
            entries = []
            for k, col in enumerate((0, E - 1)):
                bits = 0x3E01 + (layer * 3 + j * 5 + k) % 20
                if j == 1:
                    bits |= 0x8000
                value = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
                entries.append((col, value, struct.pack("<H", bits)))
            rows[layer * P + lane] = entries
    matrices["model"] = rows
    specs["per_layer_model_proj.weight"] = (
        E * D * 2,
        [(r * E * 2 + c * 2, b) for r, es in rows.items() for c, _, b in es],
    )
    chunks = []
    for ordinal, token in enumerate(IDS):
        wire = []
        logical = []
        for layer in range(L):
            packet = w.packet(
                13,
                ordinal % 2 + layer // 5,
                layer + ordinal + layer // 10,
                layer,
                down=True,
            )
            wire.append(packet)
            logical += [
                F(
                    w.decode(packet, 13, j)[0] * w.decode(packet, 13, j)[1]
                    - w.decode(packet, 13, j)[2]
                )
                for j in range(P)
            ]
        chunks.append((token * L * 176, b"".join(wire)))
        embeddings[token] = logical
    specs["per_layer_token_embd.weight"] = (V * L * 176, chunks)
    specs["per_layer_proj_norm.weight"] = (
        P * 4,
        [(0, struct.pack("<256f", *gamma(P)))],
    )
    for layer in LAYERS(L):
        gate = {}
        output = {}
        for j, r in enumerate((0, 127, 255)):
            gate[r] = [
                (c, F(x * (1 + layer / 64) + (j - 1) * (k + 1) / 1024), None)
                for k, (c, x) in enumerate(
                    zip((0, E // 2, E - 1), (1.0001221, 1.0, -1.0002441))
                )
            ]
        for j, r in enumerate((0, E // 2, E - 1)):
            output[r] = [
                (c, F(x * (1 + layer / 64) + (j - 1) * (k + 1) / 512), None)
                for k, (c, x) in enumerate(
                    zip((0, 127, 255), (0.14285715, -0.333373, 0.666621))
                )
            ]
        for label, rows, k, n in [("inp_gate", gate, E, P), ("proj", output, P, E)]:
            matrices[layer, label] = rows
            specs[f"blk.{layer}.{label}.weight"] = (
                k * n * 4,
                [
                    (r * k * 4 + c * 4, struct.pack("<f", v))
                    for r, es in rows.items()
                    for c, v, _ in es
                ],
            )
        specs[f"blk.{layer}.post_norm.weight"] = (
            E * 4,
            [(0, struct.pack("<" + "f" * E, *gamma(E, layer)))],
        )
        specs[f"blk.{layer}.layer_output_scale.weight"] = (
            4,
            [(0, struct.pack("<f", scale(layer)))],
        )
    return specs, matrices, embeddings


def project(values, rows, n, half=False):
    result = [0.0] * n
    for r, entries in rows.items():
        result[r] = F(
            math.fsum(
                (
                    struct.unpack("<e", struct.pack("<e", values[c]))[0]
                    if half
                    else values[c]
                )
                * (struct.unpack("<e", struct.pack("<e", v))[0] if half else v)
                for c, v, _ in entries
            )
        )
    return result


def prepare(
    E,
    L,
    C,
    live,
    matrices,
    embeddings,
    g,
    model_scale=None,
    embedding_scale=16.0,
    combine_scale=None,
    with_gamma=True,
):
    projected = []
    embedded = []
    ple = []
    ps = F(1 / math.sqrt(E)) if model_scale is None else model_scale
    cs = F(1 / math.sqrt(2)) if combine_scale is None else combine_scale
    for row in range(live):
        raw = project(seed(E, row), matrices["model"], L * P)
        emb = embeddings[IDS[row]]
        combined = []
        for layer in range(L):
            xs = [F(x * ps) for x in raw[layer * P : (layer + 1) * P]]
            normal = g.rms(xs, gamma(P) if with_gamma else [1.0] * P, F(1e-6))
            combined += [
                F(F(x + F(y * embedding_scale)) * cs)
                for x, y in zip(normal, emb[layer * P : (layer + 1) * P])
            ]
        projected += raw
        embedded += emb
        ple += combined
    return {"model_projected": projected, "embedded": embedded, "ple": ple}


def inject(E, L, live, layer, prepared, matrices, g, outer=False):
    data = {k: [] for k in ["gate", "slice", "active", "projected", "post", "residual"]}
    for row in range(live):
        xs = seed(E, row)
        gate = project(xs, matrices[layer, "inp_gate"], P)
        part = prepared[row * L * P + layer * P : row * L * P + (layer + 1) * P]
        active = [
            F(
                0.5
                * x
                * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
                * u
            )
            for x, u in zip(gate, part)
        ]
        projected = project(active, matrices[layer, "proj"], E)
        post = g.rms(projected, gamma(E, layer), F(1e-6))
        residual = [
            F(F(x + y) * scale(layer)) if outer else F(x + y) for x, y in zip(xs, post)
        ]
        for k, values in [
            ("gate", gate),
            ("slice", part),
            ("active", active),
            ("projected", projected),
            ("post", post),
            ("residual", residual),
        ]:
            data[k] += values
    return data


def binding(profile, cut, paths, specs):
    path = next(
        Path(p) for p in paths if Path(p).name == f"ple_{profile}_{cut}_bindings.tsv"
    )
    root = next(
        Path(p) for p in paths if Path(p).name == f"ple_{profile}_{cut}_roots.txt"
    ).read_text()
    match = re.fullmatch(r"ROOT 0 length=(\d+) alignment=(\d+)\n", root)
    assert match, root
    length = int(match[1])
    chunks = []
    layout = []
    for line in path.read_text().splitlines():
        name, offset, size, bank = line.split("\t")
        offset, size, bank = map(int, (offset, size, bank))
        assert bank == 0 and size == specs[name][0] and offset + size <= length
        assert all(
            offset + size <= x["offset"] or x["offset"] + x["bytes"] <= offset
            for x in layout
        )
        layout.append(dict(name=name, offset=offset, bytes=size))
        chunks += [(offset + at, data) for at, data in specs[name][1]]
    E, L, C = PROFILES[profile]
    mid = L // 2
    layer = {"first": 0, "last": L - 1}.get(cut, mid)
    expected = set()
    if cut in ("prepare", "observe_prepare", "complete"):
        expected |= {
            "per_layer_model_proj.weight",
            "per_layer_token_embd.weight",
            "per_layer_proj_norm.weight",
        }
    if cut not in ("prepare", "observe_prepare"):
        expected |= {
            f"blk.{layer}.{r}.weight" for r in ["inp_gate", "proj", "post_norm"]
        }
    if cut in ("first", "last", "complete"):
        expected.add(f"blk.{layer}.layer_output_scale.weight")
    assert {r["name"] for r in layout} == expected
    return length, chunks, layout


def exact_regions(text, buffers, live, C, E, L, outputs, physical):
    sizes = {r: n for r, k, n, _ in buffers}
    defs = ""
    checks = ""
    ordinal = 0

    def region(role, start, count, bitwise):
        nonlocal defs, checks, ordinal
        if count <= 0:
            return
        n = sizes[role]
        ident = f"ple_exact_{ordinal}"
        ordinal += 1
        defs += f"    %{ident}=check.tensor.view %{role} offset({start*4}) : tensor<{n}xf32> -> tensor<{count}xf32>\n"
        if bitwise:
            checks += f"      check.expect.bitwise actual(%{ident}) expected(%{ident}) : tensor<{count}xf32>\n"
        else:
            checks += f"      check.expect.approximate actual(%{ident}) expected(%{ident}) atol(0.0) rtol(0.0) nan(same) : tensor<{count}xf32>,tensor<{count}xf32>\n"

    for role, width in [
        ("ple", L * P),
        ("projected", E if physical == "inject" else L * P),
        ("embedded", L * P),
        ("gate", P),
        ("slice", P),
        ("active", P),
        ("post", E),
    ]:
        if role not in outputs:
            continue
        region(role, live * width, (C - live) * width, False)
        if sizes[role] > C * width:
            region(role, C * width, sizes[role] - C * width, True)
    if "residual" in outputs:
        region("residual", live * E, (C - live) * E, True)
    return text.replace("    check.compare<", defs + "    check.compare<", 1).replace(
        "    }\n  }\n  check.return", checks + "    }\n  }\n  check.return", 1
    )


def sensitivity(E, L, C, matrices, embeddings, g, w):
    live = min(C, 3)
    expected = prepare(E, L, C, live, matrices, embeddings, g)
    mid = L // 2
    baseline = inject(E, L, live, mid, expected["ple"], matrices, g, True)
    result = {}

    def check(name, role, actual, want):
        a, r = BUDGETS[role]
        errors = [abs(x - y) for x, y in zip(actual, want)]
        count = sum(e > a + r * abs(y) for e, y in zip(errors, want))
        assert count, (name, max(errors))
        result[name] = dict(
            role=role, max_abs=max(errors), outside_budget=count, budget=[a, r]
        )

    for name, kwargs in [
        ("model_scale", dict(model_scale=1.0)),
        ("embedding_scale", dict(embedding_scale=1.0)),
        ("combine_scale", dict(combine_scale=1.0)),
        ("gamma", dict(with_gamma=False)),
    ]:
        other = prepare(E, L, C, live, matrices, embeddings, g, **kwargs)
        check("omitted_" + name, "ple", other["ple"], expected["ple"])
    wrong = [expected["ple"][r * L * P + j] for r in range(live) for j in range(P)]
    check("wrong_layer_slice", "slice", wrong, baseline["slice"])
    last = [
        expected["ple"][r * L * P + (L - 1) * P + j]
        for r in range(live)
        for j in range(P)
    ]
    check("wrong_middle_last_slice", "slice", last, baseline["slice"])
    no_gelu = [F(x * u) for x, u in zip(baseline["gate"], baseline["slice"])]
    check("omitted_GELU", "active", no_gelu, baseline["active"])
    unnormalized = [
        F(F(x + y) * scale(mid))
        for r in range(live)
        for x, y in zip(seed(E, r), baseline["projected"][r * E : (r + 1) * E])
    ]
    check("omitted_postnorm", "residual", unnormalized, baseline["residual"])
    plain = inject(E, L, live, mid, expected["ple"], matrices, g, False)
    check("omitted_layer_scale", "residual", plain["residual"], baseline["residual"])
    values = seed(E, 0)
    codes, meta = w.quantize(values, enforce_fixture_domain=False)
    quantized = [F(v * meta[i // 32][0]) for i, v in enumerate(codes)]
    raw = project(values, matrices["model"], L * P)
    check(
        "forced_Q8_raw_projection",
        "projected",
        project(quantized, matrices["model"], L * P),
        raw,
    )
    check(
        "staged_half_raw_projection",
        "projected",
        project(values, matrices["model"], L * P, True),
        raw,
    )
    rawgate = project(values, matrices[mid, "inp_gate"], P)
    check(
        "staged_half_F32_gate",
        "gate",
        project(values, matrices[mid, "inp_gate"], P, True),
        rawgate,
    )
    return result


def checks(profile, p, m, g, w, raw, paths):
    E, L, C = PROFILES[profile]
    D = L * P
    valid = min(C, 3)
    physical = 1 if C == 1 else 64
    specs, matrices, embeddings = sparse(E, L, w)
    out = w.Emit()
    layouts = {}
    lengths = {}
    for cut in ROOTS:
        length, chunks, layout = binding(profile, cut, paths, specs)
        lengths[cut] = length
        layouts[cut] = layout
        raw.blob_initializer(out, "ple.parameters." + cut, chunks)
        raw.blob_initializer(
            out,
            "ple.guards." + cut,
            [(0, bytes([83]) * 16), (length + 16, bytes([83]) * 16)],
        )
    audit = sensitivity(E, L, C, matrices, embeddings, g, w)
    body = []
    inventory = []
    declared = set()
    for cut, active_count in [(cut, valid) for cut in ROOTS] + [
        ("complete", 0),
        ("complete", C + 1),
    ]:
        live = active_count if 0 < active_count <= C else 0
        mid = L // 2
        layer = {"first": 0, "last": L - 1}.get(cut, mid)
        name = f"ple_{profile}_{cut}_a{active_count}"
        prepared = prepare(E, L, C, live, matrices, embeddings, g)
        injected = inject(
            E,
            L,
            live,
            layer,
            prepared["ple"],
            matrices,
            g,
            cut in ("first", "last", "complete"),
        )
        seeds = [
            x
            for row in range(C)
            for x in (seed(E, row) if row < live else [math.nan] * E)
        ]
        fullple = prepared["ple"] + [0.0] * ((C - live) * D)
        buffers = [("parameters", "i8", lengths[cut], 0), ("epoch", "i32", 10, -19)]
        inputs = {}
        outputs = {}
        approx = []
        epoch = bytearray([90]) * 40
        begin = 2 if C > 1 else 0
        struct.pack_into("<5i", epoch, 12, active_count, 7, begin, 0, 0)
        inputs["epoch"] = bytes(epoch)
        if cut in ("inject", "complete"):
            buffers += [
                ("seed", "f32", C * E, -777.0),
                ("reset_count", "i32", 3, -19),
                ("residual", "f32", C * E, -991.0),
            ]
            inputs.update(
                seed=p.bytes_of(seeds, "f"), reset_count=p.bytes_of([C, 0, 0], "i")
            )
        else:
            buffers += [("residual", "f32", C * E, -991.0)]
            inputs["residual"] = p.bytes_of(seeds, "f")
        if cut in ("prepare", "observe_prepare", "complete"):
            ids = [-1] * C
            for row in range(live):
                ids[begin + row] = IDS[row]
            buffers += [("ids", "i32", C, -19)]
            inputs["ids"] = p.bytes_of(ids, "i")
        buffers += [("ple", "f32", C * D, -991.0)]
        if cut in ("prepare", "observe_prepare", "complete"):
            outputs["ple"] = p.bytes_of(fullple, "f")
            approx.append("ple")
        else:
            inputs["ple"] = p.bytes_of(fullple, "f")
        if cut not in ("prepare", "observe_prepare"):
            outputs["residual"] = p.bytes_of(
                injected["residual"] + seeds[live * E :], "f"
            )
            approx.append("residual")
        if cut == "observe_prepare":
            buffers += [
                ("projected", "f32", physical * D, -991.0),
                ("embedded", "f32", C * D, -991.0),
            ]
            values = (
                prepared["model_projected"]
                + [0.0] * ((C - live) * D)
                + [-991.0] * ((physical - C) * D)
            )
            outputs["projected"] = p.bytes_of(values, "f")
            approx.append("projected")
            outputs["embedded"] = p.bytes_of(
                prepared["embedded"] + [0.0] * ((C - live) * D), "f"
            )
        if cut == "observe_inject":
            for role, width, padded in [
                ("gate", P, physical),
                ("slice", P, C),
                ("active", P, C),
                ("projected", E, physical),
                ("post", E, C),
            ]:
                buffers.append((role, "f32", padded * width, -991.0))
                values = (
                    injected[role]
                    + [0.0] * ((C - live) * width)
                    + [-991.0] * ((padded - C) * width)
                )
                outputs[role] = p.bytes_of(values, "f")
                approx.append(role)
        order = {
            "prepare": ["parameters", "residual", "epoch", "ids", "ple"],
            "first": ["parameters", "residual", "epoch", "ple"],
            "last": ["parameters", "residual", "epoch", "ple"],
            "inject": ["parameters", "seed", "reset_count", "residual", "epoch", "ple"],
            "complete": [
                "parameters",
                "seed",
                "reset_count",
                "residual",
                "epoch",
                "ids",
                "ple",
            ],
            "observe_prepare": [
                "parameters",
                "residual",
                "epoch",
                "ids",
                "ple",
                "projected",
                "embedded",
            ],
            "observe_inject": [
                "parameters",
                "residual",
                "epoch",
                "ple",
                "gate",
                "slice",
                "active",
                "projected",
                "post",
            ],
        }[cut]
        target = ROOTS[cut]
        decl = (
            "command.decl @"
            + target
            + "() launch("
            + ",".join("%" + r + ":buffer" for r in order)
            + ")\n"
        )
        if target in declared:
            decl = ""
        declared.add(target)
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
            initializers=f"  func.call @ple.parameters.{cut}(%parameters) : (buffer)\n",
        )
        init_call = "    check.generate<@" + name + ".init>("
        lines = text.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.startswith(init_call):
                lines.insert(
                    i + 1,
                    f"    check.generate<@ple.guards.{cut}>(%parameters_owner) : (tensor<{lengths[cut]+32}xi8>) -> ()\n",
                )
                break
        else:
            raise AssertionError("missing fixture initialization")
        text = "".join(lines)
        text = exact_regions(
            text,
            buffers,
            live,
            C,
            E,
            L,
            outputs,
            "inject" if cut == "observe_inject" else "prepare",
        )
        body.append(decl + text)
        if (
            C == 17
            and active_count == valid
            and cut in ("prepare", "inject", "complete")
        ):
            for suffix in ("", "_control"):
                body.append(f"check.benchmark<@{name}> @bench_{name}{suffix}\n")
        inventory.append(
            dict(
                name=name,
                cut=cut,
                active=active_count,
                E=E,
                L=L,
                P=P,
                C=C,
                buffers=[dict(role=r, kind=k, elements=n) for r, k, n, _ in buffers],
                guarded_owner_bytes=sum(
                    n * {"i8": 1, "i32": 4, "f32": 4}[k] + 32 for _, k, n, _ in buffers
                ),
            )
        )
    return "".join(out.lines) + "".join(body), dict(
        status="materialized",
        profile=profile,
        source_roles="BF16modelprojection/Q5embedding/F32inject",
        layouts=layouts,
        inventory=inventory,
        budgets=BUDGETS,
        sensitivity=audit,
        physical_ceiling_bytes=16 * 1024**3,
        host_headroom_bytes=16 * 1024**3,
        claim="synthetic current-policy composition only; no reference/model parity or gain",
    )


def main():
    mode, profile, destination, *paths = sys.argv[1:]
    p, m, g, w, raw = helpers(paths)
    if mode == "config":
        Path(destination).write_text(config(profile, p))
        return
    text, evidence = checks(profile, p, m, g, w, raw, paths)
    Path(destination).write_text(text)
    Path(destination.replace("_checks.loom", "_cpu.json")).write_text(
        json.dumps(evidence, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
