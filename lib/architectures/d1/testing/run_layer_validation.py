#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Validate exact D1 full layers and both residual contributions with CPU oracles.

The GGUF, tensor facts, configured SOURCE/BC providers, public tools, output and
GPU lock are explicit immutable inputs/destinations. Run with the task venv.
"""

from pathlib import Path
import argparse
import importlib.util, sys, os, json, math, struct, re, subprocess, fcntl, site, time
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
for key in [
    "gguf",
    "tensor-facts",
    "provider-directory",
    "tools",
    "output",
    "gpu-lock",
]:
    parser.add_argument("--" + key, type=Path, required=True)
parser.add_argument("--layers", type=int, nargs="+", default=[0, 2, 4, 22, 23])
parser.add_argument("--phase", choices=["prepare", "execute"], default="execute")
args = parser.parse_args()
S = Path(__file__).resolve().parents[4]
T = args.tools
assert (
    sys.prefix != sys.base_prefix
    and not site.ENABLE_USER_SITE
    and not os.environ.get("PYTHONPATH")
)


def helper(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


h = helper(S / "lib/programs/ffn/testing/routed/fixtures.py", "scalar")
o = helper(S / "lib/architectures/d1/testing/oracle.py", "oracle")
raw = helper(S / "lib/architectures/lfm2/testing/run_layer_validation.py", "raw")
C, E = 17, 2048
asset = args.gguf
env = dict(os.environ, PARAMETER_GGUF=str(asset))
out = args.output
out.mkdir(parents=True, exist_ok=True)
assert args.output.is_absolute() and os.environ.get("LOOM_SERVE_DIR")
facts = json.loads(args.tensor_facts.read_text())["tensors"]
if isinstance(facts, dict):
    # Current maintained emitter records normalized extents and wire fields.
    ts = {
        name: dict(
            t, type=t["tag"], absolute_offset=t["offset"], dims=t["dims"][: t["rank"]]
        )
        for name, t in facts.items()
    }
else:
    ts = {t["name"]: t for t in facts}
model = o.ActualModel(asset, ts, h, static_capacity=C)
inputs = np.array(
    [[((j * 7 + r * 3) % 23 - 11) * 0.25 for j in range(E)] for r in range(C)],
    dtype="<f4",
)
result = {
    "status": "RUNNING",
    "criterion": {"absolute": 0.001, "relative": 0.003},
    "limits": [
        "independent actual selected full layers with both branch deltas; no full-model score claim"
    ],
    "layers": [],
}


def publish():
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


def compare(actual, expected, role):
    actual = np.asarray(actual, np.float64)
    expected = np.asarray(expected, np.float64)
    error = np.abs(actual - expected)
    budget = 0.001 + 0.003 * np.abs(expected)
    check = {
        "role": role,
        "max_abs_error": float(error.max()),
        "max_budget_fraction": float((error / budget).max()),
    }
    assert np.all(np.isfinite(actual)) and np.all(error <= budget), check
    return check


def run(module, root, arrays, writes, work):
    work.mkdir(exist_ok=True)
    capture = work / "capture"
    capture.mkdir(exist_ok=True)
    reflection = subprocess.run(
        [str(T / "reflect_parameters"), root, str(module)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    (work / "parameters.tsv").write_text(reflection.stdout)
    (work / "reflection.log").write_text(reflection.stderr)
    rr = re.findall(r"ROOT (\d+) length=(\d+) alignment=(\d+)", reflection.stderr)
    assert len(rr) == 1 and rr[0][0] == "0"
    length = int(rr[0][1])
    fd = os.memfd_create("d1-actual-layer", os.MFD_CLOEXEC)
    header = raw.header(length)
    os.ftruncate(fd, len(header) + length)
    os.pwrite(fd, header, 0)
    hashes = {}
    for line in reflection.stdout.splitlines():
        name, offset, size, bank, source = line.split("\t")
        wire = model.read(name)
        assert (
            bank == "0"
            and int(size) == len(wire)
            and int(source) == ts[name]["absolute_offset"]
        )
        assert os.pwrite(fd, wire, len(header) + int(offset)) == int(size)
        hashes[name] = raw.sha(wire)
    tensors = [f"tensor<{length}xi8>"] + [f"tensor<{len(b)}xi8>" for b in arrays]
    signature = ",".join(f"%a{i}:buffer" for i in range(len(tensors)))
    text = f"command.decl @{root}() launch({signature})\nfunc.def @noop({signature}) {{func.return}}\ncheck.scenario @actual_layer {{\ncheck.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    for i, tensor in enumerate(tensors):
        path = f"/proc/self/fd/{fd}" if i == 0 else str(work / f"arg{i}.npy")
        if i:
            raw.save(Path(path), arrays[i - 1])
        text += f'%a{i} = check.file.read.npy path("{path}") : {tensor}\n'
    text += (
        f"check.compare<@{root},@noop>("
        + ",".join(f"%a{i}" for i in range(len(tensors)))
        + ") : ("
        + ",".join(tensors)
        + ") -> () {\n"
    )
    for i, tensor in enumerate(tensors):
        if i not in writes:
            text += f"check.expect.bitwise actual(%a{i}) expected(%a{i}) : {tensor}\n"
    for i in writes:
        text += f'check.file.write.npy value(%a{i}) path("product0_call0_after_arg{i}.npy") mode(always) : {tensors[i]}\n'
    text += "}\n}\ncheck.return\n}\n"
    (work / "check.loom").write_text(text)
    command = [
        str(T / "loom-test"),
        str(work / "check.loom"),
        "--library=" + str(module),
        "--case=@actual_layer",
        "--device=amdgpu",
        "--target=amdgpu:gfx11-generic",
        "--file-output-root=" + str(capture.resolve()),
    ]
    start = time.monotonic()
    with (work / "execution.log").open("w") as log:
        completed = subprocess.run(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(fd,),
            timeout=300,
        )
    os.close(fd)
    assert completed.returncode == 0, (root, work / "execution.log")

    def captured(i):
        paths = [
            p
            for p in capture.rglob(f"product0_call0_after_arg{i}.npy")
            if p.parent.name == "actual"
        ]
        assert len(paths) == 1, (i, paths)
        return raw.load(paths[0])

    return {i: captured(i) for i in writes}, {
        "seconds_including_lock": time.monotonic() - start,
        "weights_sha256": hashes,
        "module_sha256": raw.sha(module.read_bytes()),
    }


for layer in args.layers:
    assert layer in (0, 2, 4, 22, 23)
    print("CPU FREEZE", layer, flush=True)
    item = {"layer": layer, "oracles_frozen_before_gpu": False, "runs": []}
    result["layers"].append(item)
    publish()
    expected = {}
    ranges = {}
    for n in [17, 3]:
        groups = [(0, min(9, n))] + ([(9, n - 9)] if n > 9 else [])
        rr = np.zeros((C, 3), "<i4")
        for start, length in groups:
            for row in range(start, start + length):
                rr[row] = [start, length, row - start]
        ranges[n] = rr.tobytes()
        expected[n] = model.layer(inputs[:n], layer, groups)
        np.savez(
            out / f"layer{layer}-cpu-n{n}.npz",
            input=inputs[:n],
            first_delta=expected[n][0],
            second_delta=expected[n][1],
            output=expected[n][2],
        )
    item["oracles_frozen_before_gpu"] = True
    item["oracle_sha256"] = {
        str(n): [raw.sha(value.tobytes()) for value in v] for n, v in expected.items()
    }
    publish()
    if args.phase == "prepare":
        continue
    with args.gpu_lock.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        pair = {}
        for form in ["loom", "loombc"]:
            module = args.provider_directory / ("configured_family." + form)
            for active in [17, 3, 0, -1, 18]:
                n = active if 0 < active <= C else 0
                r = bytearray(inputs.tobytes() + bytes([0x65]) * 64)
                if n < C:
                    r[n * E * 4 : C * E * 4] = struct.pack("<I", 0x7FC33445) * (
                        (C - n) * E
                    )
                count = struct.pack("<3i", active, 23, 29) + bytes([0x35]) * 64
                rr = (ranges[n] if n else ranges[17]) + bytes([0x49]) * 64
                y = bytes([0x67]) * (C * E * 4 + 64)
                work = out / f"layer{layer}-{form}-n{active}"
                work.mkdir(exist_ok=True)
                mixed, mixreceipt = run(
                    module,
                    f"validated.d1.mixer{layer}",
                    [r, count, rr, y],
                    {4},
                    work / "mixer",
                )
                final, receipt = run(
                    module,
                    f"validated.d1.layer{layer}",
                    [r, count, rr],
                    {1},
                    work / "layer",
                )
                mixed = mixed[4]
                final = final[1]
                assert mixed[C * E * 4 :] == y[C * E * 4 :] and not np.any(
                    np.frombuffer(mixed[n * E * 4 : C * E * 4], "<f4")
                )
                assert final[n * E * 4 :] == r[n * E * 4 :]
                checks = []
                if n:
                    a = np.frombuffer(mixed[: n * E * 4], "<f4").reshape(n, E)
                    b = np.frombuffer(final[: n * E * 4], "<f4").reshape(n, E)
                    checks = [
                        compare(a, expected[n][0], "first branch delta"),
                        compare(b, expected[n][2], "final residual"),
                        compare(
                            b.astype(np.float64) - inputs[:n].astype(np.float64),
                            expected[n][2].astype(np.float64)
                            - inputs[:n].astype(np.float64),
                            "final layer delta",
                        ),
                        compare(
                            b.astype(np.float64)
                            - (inputs[:n] + a).astype(np.float32).astype(np.float64),
                            expected[n][1],
                            "second branch delta",
                        ),
                    ]
                digests = [raw.sha(mixed), raw.sha(final)]
                if form == "loom":
                    pair[active] = digests
                else:
                    assert pair[active] == digests, ("SOURCEBC", layer, active)
                item["runs"].append(
                    {
                        "form": form,
                        "active": active,
                        "status": "PASS",
                        "checks": checks,
                        "outputs_sha256": digests,
                        "mixer_receipt": mixreceipt,
                        "layer_receipt": receipt,
                        "inactive_and_guards_exact": True,
                    }
                )
                publish()
                print("PASS", layer, form, active, checks, flush=True)
result["status"] = "CPU_FROZEN" if args.phase == "prepare" else "PASS"
publish()
