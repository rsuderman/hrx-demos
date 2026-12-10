#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Actual Q5_1/IQ2_S full-K sampled rows with independent canonical-Q8 goldens.

Uses catalog facts, the existing owner/NPY fixture helper and original canonical
packet math. The primary IQ2 table is an explicit hash-pinned external input;
expectations never read a production decoder/table or device output.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import site
import struct
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).parent.parent))
from raw_f16_real_assets import fixture, npy, digest, f32
from iq3_s_fixtures import helpers, canonical, inputs

TABLE_SHA = "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88"


def decode(wire, tag, width, table):
    values = []
    if tag == 7:
        for off in range(0, len(wire), 24):
            d, m, high = struct.unpack_from("<eeI", wire, off)
            for j in range(32):
                q = ((wire[off + 8 + j % 16] >> (4 * (j // 16))) & 15) | (
                    ((high >> j) & 1) << 4
                )
                values.append(f32(f32(q * d) + m))
    else:
        assert tag == 22
        for off in range(0, len(wire), 82):
            d = struct.unpack_from("<e", wire, off)[0]
            for g in range(8):
                for word in range(4):
                    ix = wire[off + 2 + 4 * g + word] | (
                        ((wire[off + 66 + g] >> (2 * word)) & 3) << 8
                    )
                    nibble = (wire[off + 74 + g] >> (4 * (word // 2))) & 15
                    scale = f32(f32(d * (0.5 + nibble)) * 0.25)
                    signs = wire[off + 34 + 4 * g + word]
                    values.extend(
                        f32(
                            f32(scale * table[8 * ix + j])
                            * (-1 if signs & (1 << j) else 1)
                        )
                        for j in range(8)
                    )
    assert len(values) == width and all(map(math.isfinite, values))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "gguf",
        "tensor-facts",
        "provider-text",
        "provider-bc",
        "runner",
        "output",
        "gpu-lock",
        "iq2-table",
    ):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "execute"), required=True)
    a = parser.parse_args()
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
    assert os.environ.get("LOOM_SERVE_DIR") and a.output.is_absolute()
    provider = {"source": a.provider_text, "bytecode": a.provider_bc}
    if a.phase == "prepare":
        assert not a.output.exists()
        a.output.mkdir(parents=True)
        facts = json.loads(a.tensor_facts.read_text())
        assert Path(facts["source_asset"]).resolve() == a.gguf.resolve()
        table = a.iq2_table.read_bytes()
        assert len(table) == 8192 and digest(table) == TABLE_SHA
        h = helpers(Path(__file__).with_name("canonical_fixtures.py"))
        tensors = facts["tensors"]
        selected_names = ["token_embd.weight"] + [
            name
            for name, t in tensors.items()
            if name.endswith("ffn_down.weight") and t["tag"] == 22
        ]
        assert len(selected_names) > 1
        record = {
            "passed": False,
            "source_asset": str(a.gguf.resolve()),
            "file_size": a.gguf.stat().st_size,
            "asset_mtime_ns": a.gguf.stat().st_mtime_ns,
            "table_sha256": TABLE_SHA,
            "oracle_source_sha256": digest(Path(__file__).read_bytes()),
            "provider_sha256": {k: digest(v.read_bytes()) for k, v in provider.items()},
            "criterion": "active abs<=1e-4+5e-4*abs(expected); bitwise inactive, guards and immutable inputs",
            "cases": [],
            "runs": [],
        }
        with a.gguf.open("rb") as source:
            for ordinal, name in enumerate(selected_names):
                t = tensors[name]
                width, columns, one0, one1 = t["dims"]
                tag = t["tag"]
                assert t["rank"] == 2 and one0 == one1 == 1 and tag in (7, 22)
                rowbytes = (width // (32 if tag == 7 else 256)) * (
                    24 if tag == 7 else 82
                )
                assert rowbytes * columns == t["bytes"]
                selected = sorted({0, columns // 2, columns - 1})
                wire = []
                identities = []
                for col in selected:
                    offset = t["offset"] + col * rowbytes
                    source.seek(offset)
                    data = source.read(rowbytes)
                    assert len(data) == rowbytes
                    wire.append(data)
                    identities.append(
                        {
                            "column": col,
                            "offset": offset,
                            "bytes": rowbytes,
                            "sha256": digest(data),
                        }
                    )
                logical = [decode(data, tag, width, table) for data in wire]
                for rows, active in ((1, 1), (8, 3)):
                    work = a.output / f"tensor{ordinal}-r{rows}"
                    work.mkdir()
                    paths = {
                        key: work / (key + ".npy")
                        for key in ("input", "weights", "count", "expected")
                    }
                    original = [inputs(h, i, width) for i in range(active)]
                    rounded = [canonical(h, row) for row in original]
                    expected = [
                        (
                            h.f32(
                                math.fsum(x * w for x, w in zip(rounded[row], weight))
                            )
                            if row < active
                            else 0.0
                        )
                        for row in range(rows)
                        for weight in logical
                    ]
                    x = (
                        [-777.0] * 4
                        + [v for row in original for v in row]
                        + [math.nan] * ((rows - active) * width)
                        + [-777.0] * 4
                    )
                    npy(
                        paths["input"],
                        "<f4",
                        struct.pack("<" + "f" * len(x), *x),
                        len(x),
                    )
                    sampled = b"".join(wire)
                    npy(
                        paths["weights"],
                        "|i1",
                        b"\xe9" * 16 + sampled + b"\xe9" * 16,
                        len(sampled) + 32,
                    )
                    npy(paths["count"], "<i4", struct.pack("<3i", active, 17, 31), 3)
                    npy(
                        paths["expected"],
                        "<f4",
                        struct.pack("<" + "f" * len(expected), *expected),
                        len(expected),
                    )
                    case = work / "case.loom"
                    case.write_text(
                        h.fixture_config(tokens=512)
                        + fixture(
                            rows,
                            width,
                            len(selected),
                            len(sampled),
                            paths,
                            tag=tag,
                            canonical=True,
                            active=active,
                        )
                    )
                    record["cases"].append(
                        {
                            "tensor": name,
                            "tag": tag,
                            "dimensions": t["dims"],
                            "selected": identities,
                            "rows": rows,
                            "active": active,
                            "fixture": str(case),
                            "fixture_sha256": digest(case.read_bytes()),
                            "inputs": {
                                str(f): digest(f.read_bytes()) for f in paths.values()
                            },
                        }
                    )
        (a.output / "prepared.json").write_text(json.dumps(record, indent=2) + "\n")
        return
    record = json.loads((a.output / "prepared.json").read_text())
    assert digest(Path(__file__).read_bytes()) == record["oracle_source_sha256"]
    assert (
        a.gguf.stat().st_size == record["file_size"]
        and a.gguf.stat().st_mtime_ns == record["asset_mtime_ns"]
    )
    assert digest(a.iq2_table.read_bytes()) == record["table_sha256"]
    assert {k: digest(v.read_bytes()) for k, v in provider.items()} == record[
        "provider_sha256"
    ]
    for case in record["cases"]:
        f = Path(case["fixture"])
        assert digest(f.read_bytes()) == case["fixture_sha256"]
        assert all(
            digest(Path(p).read_bytes()) == sha for p, sha in case["inputs"].items()
        )
    for case in record["cases"]:
        f = Path(case["fixture"])
        for form, library in provider.items():
            command = [
                str(a.runner),
                str(f),
                "--library=" + str(library),
                "--case=@actual_f16_weights",
                "--device=amdgpu",
            ]
            started = time.monotonic()
            with (
                a.gpu_lock.open("a") as lock,
                (f.parent / (form + ".log")).open("w") as log,
            ):
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=180
                )
            record["runs"].append(
                {
                    "tensor": case["tensor"],
                    "form": form,
                    "rows": case["rows"],
                    "active": case["active"],
                    "exit": result.returncode,
                    "seconds": time.monotonic() - started,
                    "command": command,
                }
            )
            (a.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")
            assert result.returncode == 0, record["runs"][-1]
        for name in case["inputs"]:
            Path(name).unlink()
    record["passed"] = True
    record["generated_npy_payloads_removed"] = True
    (a.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
