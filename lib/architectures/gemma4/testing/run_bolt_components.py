#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Bounded actual-weight PLE oracle and shared-cache ownership checks.

Uses the existing reflected-bank/capture protocol. PLE preparation uses sparse
F32 inputs and exact BF16/Q8 decoding. Injection uses the maintained residual
budget (1e-3 absolute,3e-3 relative), covering existing packed/scaled-F16 matmul
rounding as well as normalization. These are component checks, not model accuracy.
"""

import argparse
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import site
import shutil
import struct
import subprocess
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


S = Path(__file__).resolve().parents[4]
h = module(S / "lib/architectures/qwen35/testing/run_block_validation.py", "capture")
q = module(S / "lib/programs/ffn/testing/routed/fixtures.py", "scalar_quant")
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--gguf", type=Path, required=True)
p.add_argument("--emitted", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--reflector", type=Path, required=True)
p.add_argument("--observer", type=Path, required=True)
p.add_argument("--gpu-lock", type=Path, required=True)
a = p.parse_args()
assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
a.output.mkdir(parents=True, exist_ok=True)
layout = json.loads((a.emitted / "layout.json").read_text())
C, E, L, P = (
    layout["rows"],
    layout["hidden"],
    layout["layers"],
    layout.get("layer_input_width", 256),
)
assert C in (1, 17) and P == 256 and (E, L) in ((1536, 35), (2560, 42))
extended = layout["pool"] == 1088
records = {t["name"]: t for t in layout["tensors"]}
result = {"passed": False, "rows": C, "checks": []}
active = min(C, 3)
ids = np.full(C, -1, dtype="<i4")
ids[:active] = [100, 200, 300][:active]
epoch = struct.pack("<8i", 0, active, 0, active, 2, 0, 0, 0)
residual = np.zeros((C, E), dtype="<f4")
residual[:active, 0] = 127 / 128
residual[active:] = np.nan


def tensor(name):
    t = records[name]
    with a.gguf.open("rb") as file:
        file.seek(t["offset"])
        data = file.read(t["bytes"])
    K, N, tag = t["input"], t["output"], t["tag"]
    if tag == 0:
        return (
            np.frombuffer(data, dtype="<f4")
            .copy()
            .reshape((N, K) if t["rank"] == 2 else (K,))
        )
    if tag == 30:
        return (
            (np.frombuffer(data, dtype="<u2").astype("<u4") << 16)
            .view("<f4")
            .reshape(N, K)
        )
    assert tag == 12
    values = np.empty((N, K), dtype="<f4")
    for row in range(N):
        for block in range(K // 256):
            packet = data[(row * (K // 256) + block) * 144 :][:144]
            for j in range(256):
                code, scale, minimum = q.decode(packet, tag, j)
                # The established WMMA policy rounds scale/minimum to half,
                # then performs one fused half code*scale-minus-minimum step.
                # Casting the final ideal-F32 dequant alone is a different value.
                values[row, block * 256 + j] = (
                    q.H(q.H(scale) * code - q.H(minimum))
                    if C > 16
                    else scale * code - minimum
                )
    return values


def project(values, weights, tag=12):
    if tag == 0:
        return (values.astype("f8") @ weights.astype("f8").T).astype("f4")
    # Match the existing operation's activation representation before the
    # independent mathematical dot; this is not an ideal-F32 matmul oracle.
    if C <= 16:
        rows = []
        for row in values:
            codes, metadata = q.quantize(row, enforce_fixture_domain=False)
            rows.append([code * metadata[i // 32][0] for i, code in enumerate(codes)])
        prepared = np.array(rows, dtype="f4")
        return (prepared.astype("f8") @ weights.astype("f8").T).astype("f4")
    assert np.max(np.abs(values)) < 8192
    return (
        values.astype("f2").astype("f8") @ weights.astype("f2").astype("f8").T
    ).astype("f4")


def rms(xs, gamma):
    inv = 1 / np.sqrt(
        np.mean(xs.astype("f8") ** 2, axis=-1, keepdims=True)
        + np.float32(layout["epsilon"])
    )
    return (xs * inv).astype("f4") * gamma


def check(name, actual, expected, atol, rtol):
    error = np.abs(actual.astype("f8") - expected.astype("f8"))
    assert np.all(np.isfinite(actual))
    ok = bool(np.all(error <= atol + rtol * np.abs(expected)))
    result["checks"].append(
        {
            "case": name,
            "passed": ok,
            "max_absolute": float(error.max()),
            "atol": atol,
            "rtol": rtol,
        }
    )
    (a.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    assert ok, result["checks"][-1]


def execute(root, form, name, buffers):
    case = a.output / name
    case.mkdir()
    product = a.emitted / ("configured_layer." + form)
    reflected = subprocess.run(
        [str(a.reflector), root, str(product)],
        capture_output=True,
        check=True,
        text=True,
        env=dict(os.environ, PARAMETER_GGUF=str(a.gguf)),
    )
    (case / "reflection.log").write_text(reflected.stderr)
    (case / "parameters.tsv").write_text(reflected.stdout)
    length = int(re.search(r"ROOT 0 length=(\d+)", reflected.stderr)[1])
    fd = os.memfd_create("bolt-components", os.MFD_CLOEXEC)
    header = h.npy_header(length)
    os.ftruncate(fd, len(header) + length)
    os.pwrite(fd, header, 0)
    try:
        with a.gguf.open("rb", buffering=0) as source:
            for line in reflected.stdout.splitlines():
                key, offset, size, bank, origin = line.split("\t")
                assert bank == "0"
                offset, size, origin = map(int, (offset, size, origin))
                spans = [(0, size)]
                if key == "per_layer_token_embd.weight":
                    row_bytes = records[key]["bytes"] // records[key]["output"]
                    spans = [(int(i) * row_bytes, row_bytes) for i in ids[:active]]
                for start, count in spans:
                    source.seek(origin + start)
                    for position in range(0, count, 1024 * 1024):
                        data = source.read(min(count - position, 1024 * 1024))
                        assert os.pwrite(
                            fd, data, len(header) + offset + start + position
                        ) == len(data)
        for i, data in enumerate(buffers, 1):
            h.save(case / f"arg{i}.npy", data)
        declarations = ",".join(f"%a{i}:buffer" for i in range(len(buffers) + 1))
        types = ",".join(f"tensor<{n}xi8>" for n in [length, *map(len, buffers)])
        args = ",".join(f"%a{i}" for i in range(len(buffers) + 1))
        text = f"command.decl @{root}() launch({declarations})\nfunc.def @noop({declarations}) {{ func.return }}\ncheck.scenario @component {{ check.trial[1](%t:index,%e:check.entropy) {{\n"
        text += f' %a0 = check.file.read.npy path("/proc/self/fd/{fd}") : tensor<{length}xi8>\n'
        for i, data in enumerate(buffers, 1):
            text += f' %a{i} = check.file.read.npy path("{case / f"arg{i}.npy"}") : tensor<{len(data)}xi8>\n'
        text += f" check.compare<@{root},@noop>({args}) : ({types}) -> () {{ check.expect.bitwise actual(%a0) expected(%a0) : tensor<{length}xi8> }}\n }} check.return\n}}\n"
        (case / "check.loom").write_text(text)
        captures = case / "capture"
        captures.mkdir()
        command = [
            str(a.observer),
            str(case / "check.loom"),
            "--library=" + str(product),
            "--case=@component",
            "--device=amdgpu",
            "--capture-output-root=" + str(captures),
        ]
        command += [f"--capture-argument={i}" for i in range(1, len(buffers) + 1)]
        with a.gpu_lock.open("a") as lock, (case / "execution.log").open("w") as log:
            fcntl.flock(lock, fcntl.LOCK_EX)
            call = subprocess.run(
                command,
                pass_fds=(fd,),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=420,
            )
        assert call.returncode == 0, case / "execution.log"
        captured = [
            h.load(captures / f"product0_call0_after_arg{i}.npy")
            for i in range(1, len(buffers) + 1)
        ]
        for payload in case.glob("arg*.npy"):
            payload.unlink()
        shutil.rmtree(captures)
        return captured
    finally:
        os.close(fd)


# Preparation uses a one-element sparse input: BF16 projection multiplication
# is exact before the independently normalized layer slices.
wm = tensor("per_layer_model_proj.weight")
projection = residual[:active] @ wm.T
projected = projection.reshape(active, L, P) * np.float32(1 / math.sqrt(E))
gamma = tensor("per_layer_proj_norm.weight")
t = records["per_layer_token_embd.weight"]
embedded = []
with a.gguf.open("rb") as file:
    for token in ids[:active]:
        row_bytes = t["bytes"] // t["output"]
        file.seek(t["offset"] + int(token) * row_bytes)
        data = file.read(row_bytes)
        if t["tag"] == 8:
            blocks = np.frombuffer(data, dtype="u1").reshape(-1, 34)
            scales = blocks[:, :2].copy().view("<f2").astype("f4")
            values = (scales * blocks[:, 2:].view("i1")).reshape(L, P)
        else:
            assert t["tag"] == 13
            values = np.empty(L * P, dtype="f4")
            for block in range(L * P // 256):
                packet = data[block * 176 : (block + 1) * 176]
                for j in range(256):
                    code, scale, minimum = q.decode(packet, 13, j)
                    values[block * 256 + j] = scale * code - minimum
            values = values.reshape(L, P)
        embedded.append(values)
expected = np.zeros((C, L, P), dtype="f4")
expected[:active] = (rms(projected, gamma) + 16 * np.array(embedded)) * np.float32(
    1 / math.sqrt(2)
)
ple = expected.tobytes()
prior = {}
for form in ("loom", "loombc"):
    output = bytes([83]) * (len(ple) + 64)
    before = [residual.tobytes(), epoch, ids.tobytes(), output]
    after = execute("validated.gemma4.ple_prepare", form, f"prepare-{form}", before)
    assert after[:3] == before[:3] and after[3][len(ple) :] == output[len(ple) :]
    actual = np.frombuffer(after[3][: len(ple)], dtype="<f4").reshape(C, L, P)
    check("prepare-" + form, actual, expected, 1e-5, 1e-4)
    prior[form] = after[3]
assert prior["loom"] == prior["loombc"]
# Fixed independently decoded real projections; existing residual budget is
# unchanged. Inactive residuals and the prepared input bank are preserved.
for layer in (0, L - 1):
    gate = tensor(f"blk.{layer}.inp_gate.weight")
    output_weight = tensor(f"blk.{layer}.proj.weight")
    post_gamma = tensor(f"blk.{layer}.post_norm.weight")
    scale = tensor(f"blk.{layer}.layer_output_scale.weight")[0]
    x = residual[:active].copy()
    pg = project(x, gate, records[f"blk.{layer}.inp_gate.weight"]["tag"])
    gelu = 0.5 * pg * (1 + np.tanh(math.sqrt(2 / math.pi) * (pg + 0.044715 * pg**3)))
    po = project(
        gelu * expected[:active, layer],
        output_weight,
        records[f"blk.{layer}.proj.weight"]["tag"],
    )
    oracle = (x + rms(po, post_gamma)) * scale
    prior = {}
    for form in ("loom", "loombc"):
        before = [residual.tobytes() + bytes([71]) * 64, epoch, ple]
        after = execute(
            (
                "validated.gemma4.ple_last"
                if extended and layer == L - 1
                else f"validated.gemma4.ple_inject{layer}"
            ),
            form,
            f"inject{layer}-{form}",
            before,
        )
        assert after[1:] == before[1:]
        assert after[0][active * E * 4 :] == before[0][active * E * 4 :]
        actual = np.frombuffer(after[0][: active * E * 4], dtype="<f4").reshape(
            active, E
        )
        check(f"inject{layer}-{form}", actual, oracle, 1e-3, 3e-3)
        prior[form] = after[0]
    assert prior["loom"] == prior["loombc"]


def shared_state():
    """Execute the selected producers and consumers over one persistent arena."""
    M, pool, base = layout["kv"], layout["pool"], layout["cache_base"]
    producers = L - layout["shared_kv_layers"]
    pages = pool // 64
    page_map = bytearray(layout["map_bytes"])
    struct.pack_into(
        "<" + "i" * pages, page_map, layout["map_origin"], *reversed(range(pages))
    )
    normal = np.zeros((C, E), dtype="<f4")
    normal[:active, 0] = 1
    physical_rows = C if C <= 16 else ((C + 63) // 64) * 64
    output = bytes([83]) * (physical_rows * E * 4 + 64)
    for form in ("loom", "loombc"):
        arena = bytes(layout["cache_bytes"] + 64)
        steps = [
            ("page", 63, min(C, 2)),
            ("page_decode", 65, 1),
            ("window", 511, min(C, 2)),
            ("window_decode", 513, 1),
            ("dirty_reset", 0, 1),
            ("fresh_reset", 0, 1),
        ]
        if C == 1:
            steps.insert(1, ("page_next", 64, 1))
            steps.insert(4, ("window_next", 512, 1))
        reset = {}
        for label, position, n in steps:
            if label == "fresh_reset":
                arena = bytes(len(arena))
            control = struct.pack("<8i", 0, n, 0, n, position, 0, 0, 0)
            count = struct.pack("<3i", n, 0, 0)
            for kind, owner in (("local", producers - 2), ("global", producers - 1)):
                case = f"state-{form}-{label}-{kind}"
                before = [
                    normal.tobytes(),
                    count,
                    control,
                    bytes(page_map),
                    arena,
                    output,
                ]
                after = execute(
                    f"validated.gemma4.{kind}_producer",
                    form,
                    case + "-producer",
                    before,
                )
                assert after[:4] == before[:4] and after[5][-64:] == output[-64:]
                allowed = bytearray(arena)
                width = (256 if kind == "local" else 512) * (1 if E == 1536 else 2) * 2
                for plane in (0, 1):
                    origin = base + (2 * owner + plane) * pool * M * 2
                    for row in range(n):
                        logical = position + row
                        physical = (pages - 1 - logical // 64) * 64 + logical % 64
                        start = origin + physical * M * 2
                        allowed[start : start + width] = after[4][start : start + width]
                assert bytes(allowed) == after[4], (
                    case,
                    "write outside producer rows/planes",
                )
                assert after[4] != arena, (case, "producer failed to publish")
                unappended = arena
                arena = after[4]
                consumer_args = before[:4] + [arena, output]
                consumed = execute(
                    f"validated.gemma4.{kind}_consumer",
                    form,
                    case + "-consumer",
                    consumer_args,
                )
                assert consumed[:5] == consumer_args[:5], (
                    case,
                    "consumer changed inputs/cache",
                )
                assert consumed[5][-64:] == output[-64:]
                assert np.all(
                    np.isfinite(np.frombuffer(consumed[5][: n * E * 4], dtype="<f4"))
                )
                if label in ("page", "window"):
                    omitted = execute(
                        f"validated.gemma4.{kind}_consumer",
                        form,
                        case + "-omitted",
                        before[:4] + [unappended, output],
                    )
                    assert omitted[5][: n * E * 4] != consumed[5][: n * E * 4], (
                        case,
                        "append did not influence consumer",
                    )
                    # Poison every plane except the selected owner. Both opposite
                    # producer and reserved consumer planes must remain invisible.
                    poisoned = np.frombuffer(arena, dtype="u1").copy()
                    keep_start = base + 2 * owner * pool * M * 2
                    keep_end = keep_start + 2 * pool * M * 2
                    poisoned[base:keep_start] = 37
                    poisoned[keep_end : layout["cache_bytes"]] = 37
                    witness = execute(
                        f"validated.gemma4.{kind}_consumer",
                        form,
                        case + "-wrong-owner",
                        before[:4] + [poisoned.tobytes(), output],
                    )
                    assert witness[5] == consumed[5], (case, "wrong cache owner")
                if label == "dirty_reset":
                    reset[kind] = consumed[5]
                if label == "fresh_reset":
                    assert reset[kind] == consumed[5], (
                        case,
                        "dirty history survived reset",
                    )
                result["checks"].append(
                    dict(
                        case=case,
                        passed=True,
                        producer=owner,
                        position=position,
                        active=n,
                        producer_write_confined=True,
                        consumer_readonly=True,
                    )
                )
                (a.output / "results.json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )


if extended:
    shared_state()
else:
    # Consumers must read only the selected producer's newly available value row.
    # Zero keys give an independently uniform distribution; values differ across
    # producer banks and channels. Wrong-owner and reserved-plane writes are visible.
    M, pool, base = layout["kv"], layout["pool"], layout["cache_base"]
    cache = np.zeros(layout["cache_bytes"], dtype="u1")
    page_map = bytearray(layout["map_bytes"])
    struct.pack_into("<2i", page_map, 2048, 0, 1)
    normal = np.zeros((C, E), dtype="<f4")
    normal[:active, 0] = 1
    count = struct.pack("<3i", active, 0, 0)
    for layer, owner in ((24, 22), (29, 23)):
        vo = base + (2 * owner + 1) * pool * M * 2
        opposite_vo = base + (2 * (23 if owner == 22 else 22) + 1) * pool * M * 2
        plane = np.ndarray((pool, M), dtype="<f2", buffer=cache, offset=vo)
        for row in range(2 + active):
            plane[row] = np.arange(M) % 7 / 16 + row / 32
        for form in ("loom", "loombc"):
            observed = {}
            for case in ("baseline", "owner_append", "other_owner", "reserved"):
                bank = cache.copy()
                if case != "baseline":
                    offset = (
                        vo
                        if case == "owner_append"
                        else (
                            opposite_vo
                            if case == "other_owner"
                            else base + (2 * layer + 1) * pool * M * 2
                        )
                    )
                    values = np.ndarray(
                        (pool, M), dtype="<f2", buffer=bank, offset=offset
                    )
                    values[2, :16] += 2
                before = [
                    normal.tobytes(),
                    count,
                    epoch,
                    bytes(page_map),
                    bank.tobytes(),
                    bytes([83]) * ((C if C == 1 else 64) * E * 4 + 64),
                ]
                after = execute(
                    f"validated.gemma4.consumer{layer}",
                    form,
                    f"consumer{layer}-{form}-{case}",
                    before,
                )
                assert after[:5] == before[:5], (
                    layer,
                    form,
                    case,
                    "consumer mutated input/cache",
                )
                assert after[5][-64:] == before[5][-64:]
                assert np.all(
                    np.isfinite(np.frombuffer(after[5][: active * E * 4], dtype="<f4"))
                )
                observed[case] = after[5][: active * E * 4]
            assert observed["baseline"] != observed["owner_append"]
            assert (
                observed["baseline"] == observed["other_owner"] == observed["reserved"]
            )
            result["checks"].append(
                {
                    "case": f"consumer{layer}-{form}",
                    "passed": True,
                    "owner": owner,
                    "append_sensitive": True,
                    "other_owner_and_reserved_invariant": True,
                }
            )
result["passed"] = True
(a.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
