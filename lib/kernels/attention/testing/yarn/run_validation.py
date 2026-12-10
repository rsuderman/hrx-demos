# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Run maintained SOURCE/BC assertions and independently check observed QK dots."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import time

import numpy as np

import fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("products", "observer", "output", "gpu-lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--profiles", nargs="+", choices=[p.name for p in fixtures.PROFILES]
    )
    args = parser.parse_args()
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
    args.output.mkdir(parents=True, exist_ok=True)
    record = dict(
        status="running",
        runs=[],
        oracle_sha256=hashlib.sha256(Path(fixtures.__file__).read_bytes()).hexdigest(),
    )
    outputs = {}
    for profile in fixtures.PROFILES:
        if args.profiles and profile.name not in args.profiles:
            continue
        for form in ("text", "bc"):
            for case in fixtures.cases(profile):
                expected = fixtures.record(profile, *case)
                label, position, count, zero = case
                work = args.output / f"{profile.name}-{label}-{form}"
                work.mkdir(exist_ok=True)
                captures = work / "captures"
                captures.mkdir(exist_ok=True)
                for arg in ("input", "out", "frequency", "phase"):
                    data = (
                        expected["input"]
                        if arg == "input"
                        else [123.5] * (6 * profile.head)
                    )
                    guard = -321.0 if arg == "input" else 123.5
                    np.save(
                        work / (arg + ".npy"),
                        np.asarray([guard] * 4 + data + [guard] * 4, dtype="<f4"),
                        allow_pickle=False,
                    )
                check = work / "check.loom"
                check.write_text(fixtures.emit_observer(profile, case, work.resolve()))
                scenario = f"yarn.{profile.name}.{label}.observe"
                command = [
                    str(args.observer),
                    str(check),
                    "--library="
                    + str(
                        args.products
                        / (
                            f"yarn_provider_{form}."
                            + ("loom" if form == "text" else "loombc")
                        )
                    ),
                    "--case=@" + scenario,
                    "--device=amdgpu",
                    "--capture-output-root=" + str(captures.resolve()),
                    *["--capture-argument=" + str(i) for i in range(1, 8)],
                ]
                with (
                    args.gpu_lock.open("a") as lock,
                    (work / "execution.log").open("w") as log,
                ):
                    began = time.monotonic()
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    lock_wait = time.monotonic() - began
                    began = time.monotonic()
                    result = subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT
                    )
                entry = dict(
                    profile=profile.name,
                    case=label,
                    form=form,
                    command=command,
                    exit=result.returncode,
                    lock_wait_seconds=lock_wait,
                    execution_seconds=time.monotonic() - began,
                    double_phase_max_delta=expected["double_phase_max_delta"],
                    double_output_max_delta=expected["double_output_max_delta"],
                    qk=[],
                )
                record["runs"].append(entry)
                (args.output / "results.json").write_text(
                    json.dumps(record, indent=2) + "\n"
                )
                assert result.returncode == 0, work / "execution.log"
                actual = {
                    i: np.load(
                        captures / f"product0_call0_after_arg{i}.npy",
                        allow_pickle=False,
                    ).tobytes()
                    for i in range(1, 8)
                }
                # Captured owners preserve offset views, poisoned inactive inputs,
                # exact allocation guards and unrotated tails independently.
                for i, arg in enumerate(("input", "out", "frequency", "phase"), 4):
                    before = np.load(
                        work / (arg + ".npy"), allow_pickle=False
                    ).tobytes()
                    assert (
                        actual[i][:16] == before[:16]
                        and actual[i][-16:] == before[-16:]
                    ), (profile.name, label, arg, "guard")
                    if arg == "input":
                        assert actual[i] == before, (
                            profile.name,
                            label,
                            "input mutation",
                        )
                    else:
                        assert actual[i][16:-16] == actual[i - 4], (arg, "view alias")
                for i, arg in enumerate(("output", "frequency", "phase"), 1):
                    observed = np.frombuffer(actual[i], dtype="<f4").reshape(
                        3, 2, profile.head
                    )
                    reference_components = np.asarray(
                        expected[arg], dtype="<f4"
                    ).reshape(observed.shape)
                    for row in range(3):
                        valid = (
                            0 < count <= 3
                            and row < count
                            and position >= 0
                            and position + row < profile.context
                        )
                        for h in (0, 1):
                            a, b = observed[row, h], reference_components[row, h]
                            if arg == "output" and (not valid or position + row == 0):
                                assert a.tobytes() == b.tobytes(), (
                                    profile.name,
                                    label,
                                    arg,
                                    row,
                                    h,
                                    "exact",
                                )
                            else:
                                atol, rtol = (
                                    (2e-7, 2e-6)
                                    if arg != "output"
                                    else (
                                        (
                                            0.0
                                            if zero
                                            else 2e-5
                                            + 2e-5
                                            * (3.5 if h else 3.0)
                                            * expected["resolved"]["amplitude"]
                                        ),
                                        0.0,
                                    )
                                )
                                np.testing.assert_allclose(
                                    a, b, atol=atol, rtol=rtol, equal_nan=True
                                )
                            if arg == "output" and profile.rotary < profile.head:
                                assert (
                                    a[profile.rotary :].tobytes()
                                    == b[profile.rotary :].tobytes()
                                ), (profile.name, label, "tail")
                values = (
                    np.frombuffer(actual[1], dtype="<f4")
                    .reshape(3, 2, profile.head)
                    .astype(np.float64)
                )
                reference = np.asarray(expected["output"], dtype=np.float64).reshape(
                    3, 2, profile.head
                )
                source = np.asarray(expected["input"], dtype=np.float64).reshape(
                    3, 2, profile.head
                )
                for row in range(3):
                    valid = (
                        0 < count <= 3
                        and row < count
                        and position >= 0
                        and position + row < profile.context
                    )
                    if not valid:
                        continue
                    budgets = []
                    for h in (0, 1):
                        x = source[row, h]
                        bound = np.zeros(profile.head)
                        for lane in range(profile.rotary):
                            partner = (lane + profile.rotary // 2) % profile.rotary
                            bound[lane] = (
                                2e-5
                                + 2e-5
                                * (abs(x[lane]) + abs(x[partner]))
                                * expected["resolved"]["amplitude"]
                            )
                        budgets.append(bound)
                    q, k = reference[row]
                    eq, ek = budgets
                    budget = float(np.sum(eq * np.abs(k) + ek * np.abs(q) + eq * ek))
                    observed_dot = float(np.dot(values[row, 0], values[row, 1]))
                    expected_dot = float(np.dot(q, k))
                    error = abs(observed_dot - expected_dot)
                    assert error <= budget, (profile.name, label, row, error, budget)
                    dot = dict(
                        row=row,
                        actual=observed_dot,
                        expected=expected_dot,
                        absolute_error=error,
                        propagated_fixed_component_budget=budget,
                    )
                    if profile.rotary < profile.head and not zero:
                        wrong = (
                            float(np.dot(source[row, 0], source[row, 1]))
                            * expected["resolved"]["amplitude"] ** 2
                        )
                        # Nonzero untouched tails make a global A^2 score rescale
                        # observably wrong whenever the amplitude is nonunit.
                        if expected["resolved"]["amplitude"] != 1:
                            assert abs(wrong - expected_dot) > budget
                            dot["rejected_global_amplitude_squared_dot"] = wrong
                    entry["qk"].append(dot)
                entry["capture_sha256"] = {
                    str(i): hashlib.sha256(data).hexdigest()
                    for i, data in actual.items()
                }
                key = profile.name, label
                if form == "text":
                    outputs[key] = entry["capture_sha256"]
                else:
                    assert outputs[key] == entry["capture_sha256"], (
                        key,
                        "SOURCE/BC mismatch",
                    )
                for path in captures.glob("*.npy"):
                    path.unlink()
    record["status"] = "PASS"
    (args.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
