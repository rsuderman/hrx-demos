#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Actual-weight complete C17 two-span ownership and replay checks.

Compare each resident with an independent one-span execution from the same
incoming flat bank. This is a layout/state metamorphic witness, not an absolute
CPU arithmetic oracle or a timing harness. Reuse the existing native capture,
parameter reflection and byte-buffer helpers; do not read GGUF metadata here.
"""

import argparse
import array
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import site
import struct
import subprocess
import sys

from run_block_validation import digest, floats, load, npy_header, save

C, H, W, GUARD = 17, 1024, 2048, 256


def descriptors(step, gap=False):
    if not step:
        return [(2, 60, 1 if gap else 0, 3, -1), (3, 0, 5 if gap else 2, 7, -1)]
    return [(3, 62, 0, 3, -1), (2, 3, 3, 7, -1)]


def epoch(desc, extent):
    out = bytearray(4192)
    struct.pack_into("<3i", out, 0, extent, len(desc), 0)
    for i, values in enumerate(desc):
        struct.pack_into("<5i", out, 12 + i * 20, *values)
    return bytes(out)


def input_rows(step):
    # Every static row is defined, including finite holes and the logical tail.
    out = array.array(
        "f",
        (
            float(((r + 1) * 13 + c * 7 + step * 19) % 97 - 48) / 128
            for r in range(512)
            for c in range(H)
        ),
    )
    return out.tobytes()


def initial(block, geometry):
    payload = (
        geometry["gdn_state_bytes"]
        if block == "gdn0"
        else 2 * 128 * geometry["plane_token_bytes"]
    )
    cohorts = 4 if block == "gdn0" else 2
    kind = "f" if block == "gdn0" else "e"
    size = 4 if kind == "f" else 2
    state = bytearray(bytes([91]) * GUARD)
    for i in range(cohorts):
        value = (i + 1) / 32
        state += struct.pack("<" + kind, value) * (payload // size)
    state += bytes([91]) * GUARD
    rows = bytearray(2560)
    for resident, row in enumerate((3, 7)):
        read = GUARD + resident * 2 * payload if block == "gdn0" else GUARD
        write = read + payload if block == "gdn0" else GUARD
        kv = GUARD + resident * payload
        struct.pack_into(
            "<4q", rows, row * 32, read, write, kv, 60 if resident == 0 else 0
        )
        struct.pack_into(
            "<2i", rows, 2048 + row * 8, *((1, 0) if resident == 0 else (0, 1))
        )
    return bytes(state), bytes(rows), payload


def touched(block, desc, payload, geometry):
    intervals = []
    for count, position, begin, row, selected in desc:
        resident = 0 if row == 3 else 1
        if block == "gdn0":
            at = GUARD + (resident * 2 + 1) * payload
            intervals.append((at, at + payload))
        else:
            stride = geometry["plane_token_bytes"]
            for p in range(position, position + count):
                physical = (1 - p // 64) * 64 + p % 64 if resident == 0 else p
                for plane in range(2):
                    at = (
                        GUARD
                        + resident * payload
                        + plane * 128 * stride
                        + physical * stride
                    )
                    intervals.append((at, at + stride))
    return sorted(intervals)


def assert_outside(actual, before, intervals):
    cursor = 0
    for lo, hi in intervals:
        assert actual[cursor:lo] == before[cursor:lo], ("unowned state", cursor, lo)
        cursor = max(cursor, hi)
    assert actual[cursor:] == before[cursor:], ("state suffix", cursor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("emitted", "gguf", "reflector", "runner", "output", "gpu-lock"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
    assert sys.byteorder == "little"
    geometry = json.loads((args.emitted / "layout.json").read_text())
    assert geometry["hidden"] == H and geometry["pool"] == 128
    assert geometry["span_rows"] == C and geometry["span_capacity"] == 2
    assert geometry["capture_bytes"] == 512 * W * 4
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": False,
        "kind": "actual-weight-complete-span-ownership",
        "absolute_cpu_qualified": False,
        "model_performance_qualified": False,
        "runner_sha256": digest(args.runner.read_bytes()),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "runs": [],
        "comparisons": [],
        "python": {
            "executable": sys.executable,
            "prefix": sys.prefix,
            "helpers": str(
                Path(sys.modules["run_block_validation"].__file__).resolve()
            ),
        },
    }

    def publish():
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    publish()
    env = dict(os.environ, PYTHONNOUSERSITE="1", PARAMETER_GGUF=str(args.gguf))
    cross_form = {}
    with args.gpu_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report["acquired_utc"] = datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat()
        # Same conservative bounded native-correctness budget as existing gates.
        available = (
            int(
                next(
                    line.split()[1]
                    for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:")
                )
            )
            * 1024
        )
        report["host_available_before_bytes"] = available
        try:
            assert available >= 3 * 1024**3
            for form in ("loom", "loombc"):
                module = args.emitted / ("configured_blocks." + form)
                for block, layer in (("gdn0", 0), ("attention3", 3)):
                    work = args.output / (block + "-" + form)
                    work.mkdir(exist_ok=True)
                    root = "validated.qwen." + block + "_t17_s2"
                    with (
                        (work / "parameters.tsv").open("w") as out,
                        (work / "reflection.log").open("w") as err,
                    ):
                        subprocess.run(
                            [str(args.reflector), root, str(module)],
                            env=env,
                            stdout=out,
                            stderr=err,
                            check=True,
                        )
                    roots = re.findall(
                        r"ROOT (\d+) length=(\d+) alignment=(\d+)",
                        (work / "reflection.log").read_text(),
                    )
                    assert len(roots) == 1 and roots[0][0] == "0"
                    # Both literal capacities must bind the SAME immutable bank;
                    # never infer parameter offsets from matching tensor names.
                    single_root = "validated.qwen." + block + "_t17_s1"
                    with (
                        (work / "parameters-s1.tsv").open("w") as out,
                        (work / "reflection-s1.log").open("w") as err,
                    ):
                        subprocess.run(
                            [str(args.reflector), single_root, str(module)],
                            env=env,
                            stdout=out,
                            stderr=err,
                            check=True,
                        )
                    assert (work / "parameters-s1.tsv").read_bytes() == (
                        work / "parameters.tsv"
                    ).read_bytes(), "one/two span parameter layout"
                    single_roots = re.findall(
                        r"ROOT (\d+) length=(\d+) alignment=(\d+)",
                        (work / "reflection-s1.log").read_text(),
                    )
                    assert single_roots == roots
                    length = int(roots[0][1])
                    fd = os.memfd_create("qwen-span-parameters", os.MFD_CLOEXEC)
                    try:
                        header = npy_header(length)
                        os.ftruncate(fd, len(header) + length)
                        os.pwrite(fd, header, 0)
                        payloads = []
                        with args.gguf.open("rb", buffering=0) as source:
                            for line in (
                                (work / "parameters.tsv").read_text().splitlines()
                            ):
                                name, offset, size, buffer, origin = line.split("\t")
                                assert int(buffer) == 0
                                source.seek(int(origin))
                                data = source.read(int(size))
                                assert len(data) == int(size)
                                assert os.pwrite(
                                    fd, data, len(header) + int(offset)
                                ) == len(data)
                                payloads.append(
                                    {
                                        "name": name,
                                        "bytes": int(size),
                                        "origin": int(origin),
                                        "sha256": digest(data),
                                    }
                                )
                        assert sorted(x["name"] for x in payloads) == sorted(
                            geometry["bindings"][str(layer)]
                        )
                        report["runs"].append(
                            {
                                "block": block,
                                "form": form,
                                "module_sha256": digest(module.read_bytes()),
                                "payloads": payloads,
                            }
                        )
                        state0, rows, payload = initial(block, geometry)

                        def execute(label, desc, extent, step, state, capacity):
                            case = work / label
                            case.mkdir()
                            incoming = input_rows(step)
                            capture_size = geometry["capture_bytes"]
                            capture0 = struct.pack("<f", 83.0) * (capture_size // 4)
                            control = epoch(desc, extent)
                            buffers = [incoming, state, control, capture0, rows]
                            # Residual/capture owners have independent exterior guards.
                            declarations = ",".join(f"%a{i}:buffer" for i in range(6))
                            types = [f"tensor<{length}xi8>"] + [
                                f"tensor<{len(b)}xi8>" for b in buffers
                            ]
                            selected_root = (
                                "validated.qwen." + block + "_t17_s" + str(capacity)
                            )
                            fixture = f"command.decl @{selected_root}() launch({declarations})\nfunc.def @noop({declarations}) {{ func.return }}\ncheck.scenario @actual_span {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
                            fixture += f'  %a0 = check.file.read.npy path("/proc/self/fd/{fd}") : {types[0]}\n'
                            for i, data in enumerate(buffers, 1):
                                if i in (1, 4):
                                    save(
                                        case / f"arg{i}.npy",
                                        bytes([87]) * GUARD
                                        + data
                                        + bytes([87]) * GUARD,
                                    )
                                    owner_type = f"tensor<{len(data)+2*GUARD}xi8>"
                                    fixture += f'  %owner{i} = check.file.read.npy path("{case / f"arg{i}.npy"}") : {owner_type}\n'
                                    fixture += f"  %a{i} = check.tensor.view %owner{i} offset({GUARD}) : {owner_type} -> {types[i]}\n"
                                    fixture += f"  %prefix{i} = check.tensor.view %owner{i} offset(0) : {owner_type} -> tensor<{GUARD}xi8>\n  %suffix{i} = check.tensor.view %owner{i} offset({GUARD+len(data)}) : {owner_type} -> tensor<{GUARD}xi8>\n"
                                else:
                                    save(case / f"arg{i}.npy", data)
                                    fixture += f'  %a{i} = check.file.read.npy path("{case / f"arg{i}.npy"}") : {types[i]}\n'
                            fixture += f"  check.compare<@{selected_root},@noop>(%a0,%a1,%a2,%a3,%a4,%a5) : ({','.join(types)}) -> () {{\n"
                            for i in (0, 3, 5):
                                fixture += f"   check.expect.bitwise actual(%a{i}) expected(%a{i}) : {types[i]}\n"
                            for i in (1, 4):
                                for side in ("prefix", "suffix"):
                                    fixture += f"   check.expect.bitwise actual(%{side}{i}) expected(%{side}{i}) : tensor<{GUARD}xi8>\n"
                            for i in (1, 2, 4):
                                fixture += f'   check.file.write.npy value(%a{i}) path("product0_call0_after_arg{i}.npy") mode(always) : {types[i]}\n'
                            fixture += "  }\n }\n check.return\n}\n"
                            (case / "check.loom").write_text(fixture)
                            captures = case / "capture"
                            captures.mkdir()
                            with (case / "execution.log").open("w") as log:
                                result = subprocess.run(
                                    [
                                        str(args.runner),
                                        str(case / "check.loom"),
                                        "--library=" + str(module),
                                        "--case=@actual_span",
                                        "--device=amdgpu",
                                        "--target=amdgpu:gfx11-generic",
                                        "--file-output-root=" + str(captures.resolve()),
                                    ],
                                    env=env,
                                    pass_fds=(fd,),
                                    stdout=log,
                                    stderr=subprocess.STDOUT,
                                    timeout=300,
                                )
                            assert result.returncode == 0, case / "execution.log"

                            def captured(index):
                                paths = [
                                    path
                                    for path in captures.rglob(
                                        f"product0_call0_after_arg{index}.npy"
                                    )
                                    if path.parent.name == "actual"
                                ]
                                assert len(paths) == 1, (
                                    "unique native actual output",
                                    index,
                                    paths,
                                )
                                return load(paths[0])

                            output, next_state, attended = [
                                captured(i) for i in (1, 2, 4)
                            ]
                            floats(output[: C * H * 4])
                            assert (
                                output[extent * H * 4 :] == incoming[extent * H * 4 :]
                            ), "logical inactive/tail publication"
                            allowed = touched(block, desc, payload, geometry)
                            assert_outside(next_state, state, allowed)
                            if block == "gdn0":
                                assert attended == capture0, "unused public capture"
                                floats(next_state[GUARD:-GUARD])
                            else:
                                floats(attended[: C * W * 4])
                                assert (
                                    attended[C * W * 4 :] == capture0[C * W * 4 :]
                                ), "attended static tail"
                                active = {
                                    r
                                    for n, pos, begin, resident, sel in desc
                                    for r in range(begin, begin + n)
                                }
                                for row in set(range(C)) - active:
                                    assert attended[
                                        row * W * 4 : (row + 1) * W * 4
                                    ] == bytes(W * 4), "inactive attended row"
                            item = {
                                "case": label,
                                "block": block,
                                "form": form,
                                "root": selected_root,
                                "extent": extent,
                                "descriptors": desc,
                                "output_sha256": digest(output),
                                "state_sha256": digest(next_state),
                                "attended_sha256": digest(attended),
                                "guards_metadata_parameters_immutable": True,
                            }
                            report["comparisons"].append(item)
                            publish()
                            for path in captures.rglob("*.npy"):
                                path.unlink()
                            for path in case.glob("arg*.npy"):
                                path.unlink()
                            return output, next_state, attended

                        for gap in (False, True):
                            case_name = "gap" if gap else "prefix"
                            multi_state = state0
                            references = [state0, state0]
                            snapshots = []
                            # Prefix exercises dependent chunks and dirty-writer replay;
                            # gap is one bounded complete-operation addressing witness.
                            for step in range(1 if gap else 2):
                                desc = descriptors(step, gap)
                                extent = 8 if gap else 5
                                observed = execute(
                                    f"{case_name}-{step}-multi",
                                    desc,
                                    extent,
                                    step,
                                    multi_state,
                                    2,
                                )
                                for resident in range(2):
                                    reference = execute(
                                        f"{case_name}-{step}-resident{resident}",
                                        [desc[resident]],
                                        extent,
                                        step,
                                        references[resident],
                                        1,
                                    )
                                    count, position, begin, row, selected = desc[
                                        resident
                                    ]
                                    lo, hi = begin * H * 4, (begin + count) * H * 4
                                    assert (
                                        observed[0][lo:hi] == reference[0][lo:hi]
                                    ), "resident output independence"
                                    for lo, hi in touched(
                                        block, [desc[resident]], payload, geometry
                                    ):
                                        assert (
                                            observed[1][lo:hi] == reference[1][lo:hi]
                                        ), "resident state independence"
                                    if block != "gdn0":
                                        lo, hi = begin * W * 4, (begin + count) * W * 4
                                        assert (
                                            observed[2][lo:hi] == reference[2][lo:hi]
                                        ), "resident attended independence"
                                    active = {
                                        r
                                        for n, pos, begin, resident, sel in desc
                                        for r in range(begin, begin + n)
                                    }
                                    for r in set(range(extent)) - active:
                                        assert (
                                            observed[0][r * H * 4 : (r + 1) * H * 4]
                                            == reference[0][r * H * 4 : (r + 1) * H * 4]
                                        ), "defined hole independence"
                                    references[resident] = reference[1]
                                multi_state = observed[1]
                                snapshots.append(observed)
                                key = (block, case_name, step)
                                identities = tuple(digest(x) for x in observed)
                                if form == "loom":
                                    cross_form[key] = identities
                                else:
                                    assert (
                                        cross_form[key] == identities
                                    ), "SOURCE/BC full operation"
                            if gap:
                                holes = {0, 3, 4}
                                incoming = input_rows(0)
                                assert any(
                                    observed[0][r * H * 4 : (r + 1) * H * 4]
                                    != incoming[r * H * 4 : (r + 1) * H * 4]
                                    for r in holes
                                ), "dense extent witness must actually compute hole FFN rows"
                            else:
                                for step in range(2):
                                    desc = descriptors(step)
                                    replay = execute(
                                        f"reset-{step}-multi",
                                        desc,
                                        5,
                                        step,
                                        multi_state,
                                        2,
                                    )
                                    assert (
                                        replay[0] == snapshots[step][0]
                                        and replay[2] == snapshots[step][2]
                                    ), "dirty-state reset replay"
                                    for lo, hi in touched(
                                        block, desc, payload, geometry
                                    ):
                                        assert (
                                            replay[1][lo:hi]
                                            == snapshots[step][1][lo:hi]
                                        ), "reset active state"
                                    multi_state = replay[1]
                        empty = execute("empty", [], 0, 0, state0, 2)
                        assert empty[1] == state0 and empty[0] == input_rows(0)
                    finally:
                        os.close(fd)
            report["passed"] = True
        finally:
            report["released_utc"] = datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat()
            publish()
    print(
        "PASS",
        len(report["comparisons"]),
        "actual complete span executions",
        flush=True,
    )


if __name__ == "__main__":
    main()
