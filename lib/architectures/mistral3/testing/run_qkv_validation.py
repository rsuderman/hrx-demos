# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Actual Ministral3 selected-weight projection/adjacent-YaRN/temperature/cache witness, SOURCE and BC.

Uses maintained independent staged-half projection oracles plus the separately
staged YaRN oracle. This bounded first-layer seam is not full-model evidence.
"""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import site
import struct
import subprocess
import sys

import numpy as np


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def projection_rows(product, root, geometry):
    """Read physical Q/K/V extents from the selected, resolved command root."""
    source = product.read_text()
    matches = re.findall(
        r"^command\.def[^\n]*@" + re.escape(root) + r"\([^\n]*\n(.*?)^}",
        source,
        re.M | re.S,
    )
    assert len(matches) == 1, (root, "resolved command root")
    command = matches[0]
    constants = dict(re.findall(r"(%[\w$]+) = index.constant (\d+) : index", command))
    launches = re.findall(
        r"kernel.launch @llm\.platform\.\w+_scaled_f16_store\[([^]]+)\]", command
    )
    dimensions = [
        tuple(int(constants[v.strip()]) for v in launch.split(","))
        for launch in launches
    ]
    qwidth = geometry["query_heads"] * geometry["head"]
    kv = geometry["kv_heads"] * geometry["head"]
    assert len(dimensions) == 3, dimensions
    physical = dimensions[0][0]
    assert dimensions == [
        (physical, geometry["hidden"], width) for width in (qwidth, kv, kv)
    ], dimensions
    assert physical >= geometry["rows"], (physical, geometry["rows"])
    return physical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitted", "gguf", "reflector", "observer", "output", "gpu-lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sanitizer-tool", type=Path)
    parser.add_argument("--boundary", action="store_true")
    args = parser.parse_args()
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
    source = Path(__file__).resolve().parents[4]
    helpers = source / "lib/programs/projection/testing/matrix"
    module("fixtures", helpers / "fixtures.py")
    golden = module("yarn_projection_goldens", helpers / "goldens.py")
    yarn = module(
        "yarn_independent", source / "lib/kernels/attention/testing/yarn/fixtures.py"
    )
    util = module(
        "yarn_capture_bytes",
        source / "lib/architectures/qwen3/testing/run_layer_validation.py",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = json.loads((args.emitted / "layout.json").read_text())
    rows, hidden, head, qh, kh = (
        geometry[k] for k in ("rows", "hidden", "head", "query_heads", "kv_heads")
    )
    assert (rows, hidden, head, qh, kh) == (17, 3072, 128, 32, 8)
    qwidth, kv = qh * head, kh * head
    profile = next(p for p in yarn.PROFILES if p.name == "ministral")
    facts = yarn.facts(profile)
    assert facts == dict(
        low=geometry["rope_low"],
        high=geometry["rope_high"],
        amplitude=geometry["rope_amplitude"],
        factor=geometry["rope_factor"],
        step=geometry["rope_log_step"],
    )
    tensors = {t["name"]: t for t in geometry["tensors"]}
    weights = {}
    roles = ("attn_q", "attn_k", "attn_v")
    with args.gguf.open("rb", buffering=0) as checkpoint:
        for role in roles:
            name = "blk.0." + role + ".weight"
            fact = tensors[name]
            checkpoint.seek(fact["offset"])
            weights[name] = checkpoint.read(fact["bytes"])
            assert len(weights[name]) == fact["bytes"]
    record = dict(
        status="running",
        geometry=geometry,
        profile=profile.__dict__,
        runs=[],
        limits="actual Ministral3 layer0 Q/K/V projections, adjacent YaRN+Q-only temperature and F16 cache publication; no full-model or Serve claim",
    )
    record["weight_sha256"] = {
        name: util.digest(data) for name, data in weights.items()
    }
    decoded = {}
    for role in roles[:3]:
        name = "blk.0." + role + ".weight"
        f = tensors[name]
        decoded[role] = np.array(
            golden.decode_staged(weights[name], f["tag"], f["input"], f["output"]),
            dtype=np.float64,
        )
    gammas = {
        role: np.frombuffer(weights["blk.0." + role + ".weight"], dtype="<f4").tolist()
        for role in roles[3:]
    }
    inputs = [
        [yarn.f32(0.1 * math.sin((lane + 1) * 0.037 + row)) for lane in range(hidden)]
        for row in range(rows)
    ]
    prepared = [golden.prepare(row) for row in inputs]
    matrix_input = np.array([p[0] for p in prepared], dtype=np.float64)
    projection = {
        role: (
            (matrix_input @ weight.T).astype(np.float32)
            * np.array([p[2] for p in prepared], dtype=np.float32)[:, None]
        ).astype(np.float32)
        for role, weight in decoded.items()
    }
    root = (
        "validated.mistral3.qkv_prepare0"
        if args.boundary
        else "validated.mistral3.qkv0"
    )
    source_product = args.emitted / "configured_layer.loom"
    physical_rows = projection_rows(source_product, root, geometry)
    record["projection_rows"] = physical_rows
    record["source_product_sha256"] = hashlib.sha256(
        source_product.read_bytes()
    ).hexdigest()
    initial_cache = bytes([0x55]) * (
        (1024 if args.boundary else geometry["cache_bytes"]) + 64
    )
    map_data = bytearray([0x5B]) * (geometry["map_bytes"] + 64)
    for page, block in enumerate((1, 0)):
        struct.pack_into("<i", map_data, geometry["map_origin"] + page * 4, block)
    map_data = bytes(map_data)
    continuation = {}
    source_outputs = {}
    # Chunk crosses a logical page; append consumes its cache, reset starts fresh.
    cases = (
        ("initial", 2, 0),
        ("chunk", 2, 63),
        ("append", 1, 65),
        ("reset", 1, 0),
        ("empty", 0, 0),
        ("negative_count", -1, 0),
        ("invalid_count", 18, 0),
        ("negative_position", 2, -1),
        ("past_context", 1, 128),
    )
    if args.boundary:
        cases = (
            ("first_before", 1, 16383),
            ("first_at", 1, 16384),
            ("second_before", 1, 32767),
            ("second_at", 1, 32768),
            ("first_crossing", 2, 16383),
            ("second_crossing", 2, 32767),
            ("last_context", 1, 262143),
        )
    context_limit = geometry.get("context_capacity", 128)
    record["boundary_only"] = args.boundary
    record["boundary_cache_contract"] = (
        "Unreferenced cache/map passed as canaries; actual production QKV/preparation and QK dot boundary are observed, no long-history attention fidelity claim."
        if args.boundary
        else "Actual production F16 cache publication/owned write masks."
    )
    for form, extension in (("source", ".loom"), ("bc", ".loombc")):
        product = args.emitted / ("configured_layer" + extension)
        reflection = subprocess.run(
            [str(args.reflector), root, str(product)],
            text=True,
            capture_output=True,
            check=True,
            env=dict(os.environ, PARAMETER_GGUF=str(args.gguf)),
        )
        (args.output / (form + "-bindings.tsv")).write_text(reflection.stdout)
        (args.output / (form + "-reflection.log")).write_text(reflection.stderr)
        roots = re.findall(
            r"ROOT (\d+) length=(\d+) alignment=(\d+)", reflection.stderr
        )
        assert len(roots) == 1 and roots[0][0] == "0", roots
        size = int(roots[0][1])
        fd = os.memfd_create("jan-yarn-roles", os.MFD_CLOEXEC)
        header = util.npy_header(size)
        os.ftruncate(fd, len(header) + size)
        os.pwrite(fd, header, 0)
        bindings = []
        for line in reflection.stdout.splitlines():
            name, offset, length, buffer, source_offset = line.split("\t")
            assert int(buffer) == 0 and name in weights
            assert int(source_offset) == tensors[name]["offset"] and int(length) == len(
                weights[name]
            )
            assert os.pwrite(fd, weights[name], len(header) + int(offset)) == int(
                length
            )
            bindings.append(name)
        assert set(bindings) == set(weights)
        try:
            for case, n, position in cases:
                work = args.output / (case + "-" + form)
                work.mkdir(exist_ok=True)
                epoch = bytearray([0x5A]) * 2096
                struct.pack_into("<3i", epoch, 0, 1, 1, 1)
                struct.pack_into("<5i", epoch, 12, n, position, 0, 0, 0)
                before = continuation[form] if case == "append" else initial_cache
                poison = struct.pack("<I", 0x7FC55667)
                payloads = [
                    None,
                    np.asarray(inputs, dtype="<f4").tobytes() + poison * 16,
                    poison * (physical_rows * qwidth + 16),
                    poison * (physical_rows * kv + 16),
                    poison * (physical_rows * kv + 16),
                    poison * (rows * qwidth + 16),
                    poison * (rows * kv + 16),
                    bytes(epoch),
                    map_data,
                    before,
                ]
                for i, data in enumerate(payloads[1:], 1):
                    util.save(work / f"arg{i}.npy", data)
                sizes = [size] + [len(data) for data in payloads[1:]]
                names = [f"%a{i}" for i in range(10)]
                types = [f"tensor<{s}xi8>" for s in sizes]
                params = ",".join(f"{name}:buffer" for name in names)
                body = [
                    f"command.decl @{root}() launch({params})",
                    f"func.def @noop({params}) {{ func.return }}",
                    "check.scenario @actual_jan_yarn {",
                    " check.trial[1](%trial:index,%entropy:check.entropy) {",
                ]
                for i in range(10):
                    path = (
                        f"/proc/self/fd/{fd}" if i == 0 else str(work / f"arg{i}.npy")
                    )
                    body.append(
                        f'  {names[i]} = check.file.read.npy path("{path}") : {types[i]}'
                    )
                body.append(
                    f'  check.compare<@{root},@noop>({",".join(names)}) : ({",".join(types)}) -> () {{'
                )
                for i in (0, 1, 7, 8):
                    body.append(
                        f"   check.expect.bitwise actual({names[i]}) expected({names[i]}) : {types[i]}"
                    )
                body += ["  }", " }", " check.return", "}"]
                check = work / "check.loom"
                check.write_text("\n".join(body) + "\n")
                if args.sanitizer_tool and form == "source" and case == "initial":
                    sanitizer_command = [
                        str(args.sanitizer_tool),
                        str(check),
                        "--library=" + str(product),
                        "--case=@actual_jan_yarn",
                        "--device=amdgpu",
                        "--sanitizer=access",
                    ]
                    with args.gpu_lock.open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        sanitized = subprocess.run(
                            sanitizer_command,
                            capture_output=True,
                            text=True,
                            pass_fds=(fd,),
                            env=dict(os.environ, PARAMETER_GGUF=str(args.gguf)),
                        )
                    (work / "access-check.log").write_text(sanitized.stdout)
                    (work / "access-check.stderr").write_text(sanitized.stderr)
                    report = json.loads(sanitized.stdout)
                    record["sanitizer"] = dict(
                        command=sanitizer_command,
                        exit=sanitized.returncode,
                        report=report,
                    )
                    (args.output / "results.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                    assert (
                        sanitized.returncode == 0
                        and report["trial_count"] == 1
                        and report["failed_trial_count"] == 0
                    ), (work / "access-check.log")
                    assert all(
                        t.get("device_events", {}).get("unhandled_error_count", 0) == 0
                        and t.get("device_events", {}).get("captured_count", 0) == 0
                        for t in report["trials"]
                    ), report
                capture = work / "capture"
                capture.mkdir(exist_ok=True)
                command = [
                    str(args.observer),
                    str(check),
                    "--library=" + str(product),
                    "--case=@actual_jan_yarn",
                    "--device=amdgpu",
                    "--capture-output-root=" + str(capture.resolve()),
                    *["--capture-argument=" + str(i) for i in range(1, 10)],
                ]
                with (
                    args.gpu_lock.open("a") as lock,
                    (work / "execution.log").open("w") as log,
                ):
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    result = subprocess.run(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=(fd,),
                        env=dict(os.environ, PARAMETER_GGUF=str(args.gguf)),
                    )
                entry = dict(
                    case=case,
                    form=form,
                    command=command,
                    exit=result.returncode,
                    comparisons=[],
                )
                record["runs"].append(entry)
                (args.output / "results.json").write_text(
                    json.dumps(record, indent=2) + "\n"
                )
                assert result.returncode == 0, work / "execution.log"
                actual = {
                    i: util.load(capture / f"product0_call0_after_arg{i}.npy")
                    for i in range(1, 10)
                }
                for i in (1, 7, 8):
                    assert actual[i] == payloads[i], (case, form, "immutable", i)
                for i, width in ((2, qwidth), (3, kv), (4, kv), (5, qwidth), (6, kv)):
                    extent = (physical_rows if i < 5 else rows) * width * 4
                    assert actual[i][extent:] == payloads[i][extent:], (
                        case,
                        form,
                        "guard",
                        i,
                    )
                valid_n = 0 < n <= rows
                valid_position = (
                    valid_n and position >= 0 and position + n <= context_limit
                )
                if valid_n:
                    for i, role, width in (
                        (2, "attn_q", qwidth),
                        (3, "attn_k", kv),
                        (4, "attn_v", kv),
                    ):
                        comparison, passed = util.close(
                            np.frombuffer(actual[i], dtype="<f4")[: n * width].tolist(),
                            projection[role][:n].ravel().tolist(),
                            role,
                        )
                        entry["comparisons"].append(comparison)
                        assert passed, comparison
                for i, raw_i, heads in ((5, 2, qh), (6, 3, kh)):
                    width = heads * head
                    observed = np.frombuffer(
                        actual[i][: rows * width * 4], dtype="<f4"
                    ).reshape(rows, width)
                    raw = np.frombuffer(
                        actual[raw_i][: physical_rows * width * 4], dtype="<f4"
                    ).reshape(physical_rows, width)
                    max_ratio = 0.0
                    for row in range(rows):
                        if not (
                            valid_n
                            and row < n
                            and position >= 0
                            and position + row < context_limit
                        ):
                            assert observed[row].tobytes() == bytes(width * 4), (
                                case,
                                form,
                                "inactive",
                                i,
                                row,
                            )
                            continue
                        for hd in range(heads):
                            start = hd * head
                            normalized = raw[row, start : start + head].tolist()
                            permuted = normalized[::2] + normalized[1::2]
                            values, _, _ = yarn.rotate(
                                permuted, position + row, profile, facts
                            )
                            expected = [
                                values[lane // 2 + (lane % 2) * 64]
                                for lane in range(head)
                            ]
                            temperature = (
                                yarn.f32(
                                    1
                                    + float(yarn.f32(0.1))
                                    * math.log((position + row) // 16384 + 1)
                                )
                                if i == 5
                                else 1.0
                            )
                            expected = [
                                yarn.f32(value * temperature) for value in expected
                            ]
                            budget = np.array(
                                [
                                    2e-5
                                    + 2e-5
                                    * (
                                        abs(normalized[lane])
                                        + abs(normalized[lane ^ 1])
                                    )
                                    * facts["amplitude"]
                                    for lane in range(head)
                                ]
                            )
                            budget = abs(temperature) * budget + (
                                3e-7 * np.abs(expected)
                                + 2**-23 * np.maximum(1, np.abs(expected))
                                if i == 5
                                else 0
                            )
                            errors = np.abs(
                                observed[row, start : start + head].astype(np.float64)
                                - expected
                            )
                            assert np.all(np.isfinite(errors)) and np.all(
                                errors <= budget
                            ), (
                                case,
                                form,
                                "norm/rotary",
                                i,
                                row,
                                hd,
                                float(np.max(errors / budget)),
                            )
                            max_ratio = max(max_ratio, float(np.max(errors / budget)))
                    entry["comparisons"].append(
                        dict(
                            stage="Q" if i == 5 else "K",
                            maximum_error_budget_ratio=max_ratio,
                        )
                    )
                expected_cache = bytearray(before)
                if valid_position and not args.boundary:
                    for row in range(n):
                        logical = position + row
                        physical = (1, 0)[logical // 64] * 64 + logical % 64
                        for plane, i in ((0, 6), (1, 4)):
                            values = (
                                np.frombuffer(
                                    actual[i][row * kv * 4 : (row + 1) * kv * 4],
                                    dtype="<f4",
                                )
                                .astype("<f2")
                                .tobytes()
                            )
                            offset = (
                                geometry["cache_base"]
                                + plane * geometry["pool"] * kv * 2
                                + physical * kv * 2
                            )
                            expected_cache[offset : offset + len(values)] = values
                assert actual[9] == expected_cache, (
                    case,
                    form,
                    "F16 cache order/preservation",
                )
                if case == "chunk":
                    continuation[form] = actual[9]
                for i in (2, 3, 4, 5, 6, 9):
                    key = case, i
                    if form == "source":
                        source_outputs[key] = util.digest(actual[i])
                    else:
                        assert source_outputs[key] == util.digest(actual[i]), (
                            case,
                            i,
                            "SOURCE/BC",
                        )
                entry["capture_sha256"] = {
                    str(i): util.digest(data) for i, data in actual.items()
                }
                for path in capture.glob("*.npy"):
                    path.unlink()
                for path in work.glob("arg*.npy"):
                    path.unlink()
        finally:
            os.close(fd)
    record["status"] = "PASS"
    (args.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
