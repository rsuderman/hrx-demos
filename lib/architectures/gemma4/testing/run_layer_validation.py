# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sparse independent Gemma4 family arithmetic and padded state ownership.

The existing Q4/Q6 wire encoders and staged rotary oracle are test helpers.
Expected residuals and cache values are frozen before public GPU observation.
Small Q/K gammas and alternating V signs keep raw-dot scale observable.
Actual-weight mode proves state/ABI behavior only, never numerical fidelity.
"""

import argparse
import array
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import site
import struct
import subprocess
import sys
from types import SimpleNamespace


def helper(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
RAW = helper(HERE.parents[1] / "lfm2/testing/run_layer_validation.py", "lfm2_wire")
ROT = helper(
    HERE.parents[2] / "kernels/attention/testing/h512/fixtures.py", "h512_scalar"
)
F, H = RAW.f32, RAW.f16
E, EPS = 3840, F(1e-6)
COEFFICIENT = {
    "attn_q": 0.5,
    "attn_k": 0.75,
    "attn_v": -0.5,
    "attn_output": 0.5,
    "ffn_gate": 1.0,
    "ffn_up": 0.5,
    "ffn_down": 1.0,
}
GAMMA = {
    "attn_norm": (2.0, 0.5),
    "post_attention_norm": (0.5, -1.0),
    "ffn_norm": (-0.75, 1.5),
    "post_ffw_norm": (1.25, 0.25),
}
sha = RAW.sha


def gamma(role, width):
    if role == "attn_q_norm":
        return [F(0.025 + 0.005 * (i % 3)) for i in range(width)]
    if role == "attn_k_norm":
        return [F(0.03125 + 0.00390625 * (i % 4)) for i in range(width)]
    a, b = GAMMA[role]
    return [a] * (width // 2) + [b] * (width // 2)


def scale(layer):
    return F(1 + 0.125 * (layer % 3 + 1))


def norm_pair(pair, gammas):
    mean = F(math.fsum(F(x * x) for x in pair) * 0.5)
    inverse = F(1 / math.sqrt(F(mean + EPS)))
    return tuple(F(F(x * inverse) * g) for x, g in zip(pair, gammas))


def project(value, coefficient, rows):
    # Existing policy: canonical Q8_1 for C<=16, scaled F16 otherwise.
    # All bounded sparse activations have exponent zero in the F16 policy.
    prepared = F(127 * H(F(value / 127))) if rows <= 16 else F(H(value))
    return F(prepared * coefficient)


def oracle(pairs, layers, histories, base, rows):
    result = list(pairs)
    history = {layer: dict(values) for layer, values in histories.items()}
    for layer in layers:
        global_layer = layer % 6 == 5
        width, heads = (
            (512, 4 if E == 5376 else 1)
            if global_layer
            else (256, 16 if E == 5376 else 8)
        )
        pairs_count = 64 if global_layer else 128
        step = F(-2 * math.log(F(1e6 if global_layer else 1e4)) / width)
        stored = history.setdefault(layer, {})
        qrows = []
        for row, pair in enumerate(result):
            normal = norm_pair(pair, GAMMA["attn_norm"])[0]
            qraw = project(normal, 0.5, rows)
            kraw = project(normal, 0.75, rows)
            vraw = kraw if global_layer else project(normal, -0.5, rows)
            q = ROT.rotary(
                SimpleNamespace(F=F),
                ROT.rms(
                    SimpleNamespace(F=F),
                    [qraw] * width,
                    gamma("attn_q_norm", width),
                    EPS,
                ),
                pairs_count,
                step,
                base + row,
            )
            k = ROT.rotary(
                SimpleNamespace(F=F),
                ROT.rms(
                    SimpleNamespace(F=F),
                    [kraw] * width,
                    gamma("attn_k_norm", width),
                    EPS,
                ),
                pairs_count,
                step,
                base + row,
            )
            v = ROT.rms(SimpleNamespace(F=F), [vraw] * width, [1.0] * width, EPS)
            stored[base + row] = ([H(x) for x in k] * heads, [H(x) for x in v] * heads)
            qrows.append(q)
        mixed = []
        for row, q in enumerate(qrows):
            position = base + row
            positions = range(
                max(0, position - 1023) if not global_layer else 0, position + 1
            )
            scores = [
                math.fsum(a * b for a, b in zip(q, stored[p][0][:width]))
                for p in positions
            ]
            maximum = max(scores)
            probabilities = [math.exp(x - maximum) for x in scores]
            value = F(
                math.fsum(p * stored[t][1][0] for p, t in zip(probabilities, positions))
                / math.fsum(probabilities)
            )
            mixed.append(project(value, 0.5, rows))
        after_attention = []
        for pair, value in zip(result, mixed):
            addition = norm_pair((value, value), GAMMA["post_attention_norm"])
            after_attention.append(tuple(F(x + y) for x, y in zip(pair, addition)))
        result = []
        for pair in after_attention:
            normal = norm_pair(pair, GAMMA["ffn_norm"])[0]
            g, up = project(normal, 1.0, rows), project(normal, 0.5, rows)
            # tanh GeGLU, staged F32 independently from the device implementation.
            inner = F(
                F(math.sqrt(2 / math.pi)) * F(g + F(F(0.044715) * F(F(g * g) * g)))
            )
            gelu = F(F(F(0.5) * g) * F(1 + F(math.tanh(inner))))
            active = F(gelu * up)
            down = project(active, 1.0, rows)
            addition = norm_pair((down, down), GAMMA["post_ffw_norm"])
            result.append(
                tuple(F(F(x + y) * scale(layer)) for x, y in zip(pair, addition))
            )
    return result, history


def ffn_oracle(pairs, rows):
    result = []
    for pair in pairs:
        normal = norm_pair(pair, GAMMA["ffn_norm"])[0]
        gate, up = project(normal, 1.0, rows), project(normal, 0.5, rows)
        inner = F(
            F(math.sqrt(2 / math.pi))
            * F(gate + F(F(0.044715) * F(F(gate * gate) * gate)))
        )
        gelu = F(F(F(0.5) * gate) * F(1 + F(math.tanh(inner))))
        active = F(gelu * up)
        down = project(active, 1.0, rows)
        addition = norm_pair((down, down), GAMMA["post_ffw_norm"])
        result.append(tuple(F(x + y) for x, y in zip(pair, addition)))
    return result


def write_recipe(fd, origin, name, size, tensors):
    tensor = tensors[name]
    dims, tag = tensor["dims"], tensor["type"]
    layer, role = re.fullmatch(r"blk\.(\d+)\.(.+)\.weight", name).groups()
    layer = int(layer)
    if role == "layer_output_scale":
        data = struct.pack("<f", scale(layer))
        assert len(data) == size
        os.pwrite(fd, data, origin)
    elif role.endswith("_norm"):
        values = gamma(role, dims[0])
        data = struct.pack("<" + "f" * len(values), *values)
        assert len(data) == size
        os.pwrite(fd, data, origin)
    else:
        block, width = (32, 22) if tag == 6 else (256, {12: 144, 14: 210}[tag])
        stride = dims[0] // block * width
        assert len(dims) == 2 and size == stride * dims[1]
        # Independent Q5_0 first-block coefficients: code17 - zero-point16.
        wire = (
            (
                struct.pack("<e", COEFFICIENT[role] / 32)
                + bytes([255]) * 4
                + bytes([17]) * 16
            )
            if tag == 6
            else RAW.block(tag, COEFFICIENT[role])
        )
        for row in range(dims[1]):
            os.pwrite(fd, wire, origin + row * stride)


def check_values(actual, expected, label):
    assert len(actual) == len(expected)
    maximum = 0.0
    for index, (a, b) in enumerate(zip(actual, expected)):
        assert math.isfinite(a) and abs(a - b) <= 0.001 + 0.003 * abs(b), (
            label,
            index,
            a,
            b,
        )
        maximum = max(maximum, abs(a - b))
    return maximum


def main():
    global E, EPS
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "emitted",
        "header",
        "gguf",
        "reflector",
        "runner",
        "output",
        "gpu-lock",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--actual-weights", action="store_true")
    parser.add_argument("--roots", default="layer0,layer5")
    args = parser.parse_args()
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
    args.output.mkdir(parents=True, exist_ok=True)
    # Keep the whole SOURCE/BC state/reset comparison under one shared lease.
    with args.gpu_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        validate(args)


def validate(args):
    global E, EPS
    tensors = {t["name"]: t for t in json.loads(args.header.read_text())["tensors"]}
    for tensor in tensors.values():
        tensor.setdefault("dims", tensor.get("dimensions"))
        tensor.setdefault("type", tensor.get("storage_type"))
    layout = json.loads((args.emitted / "layout.json").read_text())
    C, P, KV, B = layout["rows"], layout["pool"], layout["kv"], layout["cache_base"]
    E, EPS = layout["hidden"], F(layout["epsilon"])
    family = layout.get("family", "gemma4")
    ffn_only = layout.get("ffn_only", False)
    assert family in ("gemma3", "gemma4")
    assert ffn_only or (
        C in (1, 17) and P == 128 and KV == (4096 if E == 5376 else 2048) and B == 1284
    )
    env = dict(os.environ, PARAMETER_GGUF=str(args.gguf))
    results = {
        "layout": layout,
        "mode": (
            "actual state/ABI" if args.actual_weights else "independent sparse scalar"
        ),
        "budget": {"absolute": 0.001, "relative": 0.003},
        "runs": [],
    }
    parity = {}
    for extension in ("loom", "loombc"):
        module = args.emitted / ("configured_layer." + extension)
        for suffix in args.roots.split(","):
            layers = (
                []
                if ffn_only
                else [4, 5, 6] if suffix == "boundary" else [int(suffix[5:])]
            )
            root = f"validated.{family}." + suffix
            reflection = subprocess.run(
                [str(args.reflector), root, str(module)],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            prefix = args.output / (extension + "-" + suffix)
            prefix.with_suffix(".parameters.tsv").write_text(reflection.stdout)
            prefix.with_suffix(".reflection.log").write_text(reflection.stderr)
            roots = re.findall(
                r"ROOT (\d+) length=(\d+) alignment=(\d+)", reflection.stderr
            )
            assert len(roots) == 1 and roots[0][0] == "0", roots
            length = int(roots[0][1])
            fd = os.memfd_create("gemma4-weights", os.MFD_CLOEXEC)
            preamble = RAW.header(length)
            os.ftruncate(fd, len(preamble) + length)
            os.pwrite(fd, preamble, 0)
            payloads = []
            with args.gguf.open("rb", buffering=0) as checkpoint:
                for line in reflection.stdout.splitlines():
                    name, offset, size, bank, source = line.split("\t")
                    assert bank == "0"
                    offset, size, source = map(int, (offset, size, source))
                    assert source == tensors[name]["absolute_offset"]
                    if args.actual_weights:
                        checkpoint.seek(source)
                        remaining, destination, digest = (
                            size,
                            len(preamble) + offset,
                            hashlib.sha256(),
                        )
                        while remaining:
                            chunk = checkpoint.read(min(remaining, 1024 * 1024))
                            assert chunk
                            digest.update(chunk)
                            assert os.pwrite(fd, chunk, destination) == len(chunk)
                            remaining -= len(chunk)
                            destination += len(chunk)
                        payloads.append(
                            {
                                "name": name,
                                "source": source,
                                "size": size,
                                "sha256": digest.hexdigest(),
                            }
                        )
                    else:
                        write_recipe(fd, len(preamble) + offset, name, size, tensors)
            before = bytes([0x33]) * (layout["cache_bytes"] + 64)
            histories = {}
            fresh = None
            cases = [
                ("fresh", C, 0),
                *(
                    [("fill17", 17, 17), ("fill34", 17, 34), ("page-crossing", 17, 51)]
                    if C == 17
                    else []
                ),
                ("append", 1, C),
                ("dirty-reset", C, 0),
                ("partial", min(3, C), C),
                ("inactive", 0, C),
                ("negative", -1, C),
                ("oversize", C + 1, 0),
                *(
                    []
                    if ffn_only
                    else [("outside", 1, 128), ("crossing", C, 128 - C + 1)]
                ),
                *(
                    [("physical-limit", 64, 0), ("beyond-physical", 65, 0)]
                    if ffn_only and C == 17
                    else []
                ),
            ]
            for label, active, base in cases:
                work = args.output / (prefix.name + "-" + label)
                work.mkdir(exist_ok=True)
                effective = (
                    active
                    if 0 <= active <= C and 0 <= base and base + active <= 128
                    else 0
                )
                if ffn_only and C <= 16:
                    # Retained small Gemma3 consumers use the legacy positive
                    # prefix contract, which has no logical-C rejection.
                    effective = max(0, min(C, active))
                pairs = [
                    (
                        F(
                            (-1 if (base + r) % 2 else 1)
                            * (1 + 0.125 * r + 0.0625 * base)
                        ),
                        F(0.5 + 0.0625 * r + 0.03125 * base),
                    )
                    for r in range(C)
                ]
                residual = (
                    b"".join(
                        (
                            struct.pack("<f", a) * (E // 2)
                            + struct.pack("<f", b) * (E // 2)
                            if r < max(0, min(C, active))
                            else struct.pack("<I", 0x7FC00000) * E
                        )
                        for r, (a, b) in enumerate(pairs)
                    )
                    + bytes([0x55]) * 64
                )
                # Reset intentionally retains dirty future rows; base0 is the visibility boundary.
                if base == 0:
                    histories = {}
                expected, next_history = (
                    (ffn_oracle(pairs[:effective], C), histories)
                    if effective and not args.actual_weights and ffn_only
                    else (
                        oracle(pairs[:effective], layers, histories, base, C)
                        if effective and not args.actual_weights
                        else ([], histories)
                    )
                )
                frozen_sha = sha(
                    json.dumps(
                        {"residual": expected, "cache": next_history}, sort_keys=True
                    ).encode()
                )
                control = bytearray([0x71]) * 64
                struct.pack_into("<5i", control, 12, active, base, 0, 0, 0)
                page_map = bytearray([0x59]) * (layout["map_bytes"] + 64)
                if not ffn_only:
                    struct.pack_into("<2i", page_map, 2048, 1, 0)
                names = ["p", "r", "c", "m", "k"]
                data = [None, residual, bytes(control), bytes(page_map), before]
                sizes = [length] + [len(x) for x in data[1:]]
                decl = ",".join("%" + n + ":buffer" for n in names)
                fixture = f"command.decl @{root}() launch({decl})\nfunc.def @noop({decl}) {{ func.return }}\ncheck.scenario @gemma4_layer {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
                for name, size, value in zip(names, sizes, data):
                    path = (
                        Path(f"/proc/self/fd/{fd}")
                        if name == "p"
                        else work / (name + ".npy")
                    )
                    if value is not None:
                        RAW.save(path, value)
                    fixture += f'  %{name} = check.file.read.npy path("{path}") : tensor<{size}xi8>\n'
                fixture += f"  check.compare<@{root},@noop>({','.join('%'+n for n in names)}) : ({','.join(f'tensor<{s}xi8>' for s in sizes)}) -> () {{\n"
                for n in ("p", "c", "m"):
                    size = sizes[names.index(n)]
                    fixture += f"   check.expect.bitwise actual(%{n}) expected(%{n}) : tensor<{size}xi8>\n"
                for index in (1, 4):
                    fixture += f'   check.file.write.npy value(%{names[index]}) path("product0_call0_after_arg{index}.npy") mode(always) : tensor<{sizes[index]}xi8>\n'
                fixture += "  }\n }\n check.return\n}\n"
                (work / "fixture.loom").write_text(fixture)
                capture = work / "capture"
                capture.mkdir()
                command = [
                    str(args.runner),
                    str(work / "fixture.loom"),
                    "--library=" + str(module),
                    "--case=@gemma4_layer",
                    "--device=amdgpu",
                    "--file-output-root=" + str(capture.resolve()),
                ]
                with (work / "execution.log").open("w") as log:
                    run = subprocess.run(
                        command,
                        env=env,
                        pass_fds=(fd,),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=300,
                    )
                assert run.returncode == 0, (root, extension, label, work)

                def captured(index):
                    paths = [
                        path
                        for path in capture.rglob(
                            f"product0_call0_after_arg{index}.npy"
                        )
                        if path.parent.name == "actual"
                    ]
                    assert len(paths) == 1, (index, paths)
                    return RAW.load(paths[0])

                output, cache = captured(1), captured(4)
                assert output[effective * E * 4 :] == residual[effective * E * 4 :], (
                    root,
                    label,
                    "inactive/guard changed",
                )
                observed = array.array("f")
                observed.frombytes(output[: effective * E * 4])
                assert all(math.isfinite(x) for x in observed)
                if effective:
                    assert (
                        output[: effective * E * 4] != residual[: effective * E * 4]
                    ), (root, label, "residual unchanged")
                maximum = 0.0
                if not args.actual_weights:
                    expectation = [
                        v for pair in expected for v in pair for _ in range(E // 2)
                    ]
                    maximum = check_values(
                        observed, expectation, (root, label, "residual")
                    )
                allowed = []
                for layer in layers:
                    width, heads = (
                        (512, 4 if E == 5376 else 1)
                        if layer % 6 == 5
                        else (256, 16 if E == 5376 else 8)
                    )
                    for plane in (0, 1):
                        for position in range(base, base + effective):
                            physical = (1, 0)[position // 64] * 64 + position % 64
                            origin = (
                                B + (2 * layer + plane) * P * KV * 2 + physical * KV * 2
                            )
                            allowed.append((origin, origin + width * heads * 2))
                            values = struct.unpack_from(
                                "<" + "e" * (width * heads), cache, origin
                            )
                            assert all(math.isfinite(v) for v in values)
                            if not args.actual_weights:
                                maximum = max(
                                    maximum,
                                    check_values(
                                        values,
                                        next_history[layer][position][plane],
                                        (root, label, "cache"),
                                    ),
                                )
                cursor = 0
                for begin, end in sorted(allowed):
                    assert cache[cursor:begin] == before[cursor:begin], (
                        root,
                        label,
                        "cache ownership",
                        cursor,
                        begin,
                    )
                    cursor = end
                assert cache[cursor:] == before[cursor:], (root, label, "cache tail")
                if label == "fresh":
                    fresh = sha(output)
                if label == "dirty-reset":
                    assert sha(output) == fresh, (root, "dirty reset replay")
                key = (suffix, label)
                value = (sha(output), sha(cache))
                if extension == "loom":
                    parity[key] = value
                else:
                    assert value == parity[key], (root, label, "SOURCEBC mismatch")
                results["runs"].append(
                    {
                        "root": root,
                        "module": str(module),
                        "module_sha256": sha(module.read_bytes()),
                        "case": label,
                        "active": active,
                        "base": base,
                        "exit": run.returncode,
                        "command": command,
                        "frozen_expectation_sha256": frozen_sha,
                        "result_sha256": sha(output),
                        "cache_sha256": sha(cache),
                        "maximum_absolute_error": maximum,
                        "actual_weight_payloads": payloads,
                    }
                )
                (args.output / "results.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
                before = cache
                histories = next_history
                for path in work.glob("*.npy"):
                    path.unlink()
                shutil.rmtree(capture)
            os.close(fd)
    print(
        json.dumps(
            {"runs": len(results["runs"]), "mode": results["mode"], "result": "PASS"}
        )
    )


if __name__ == "__main__":
    main()
