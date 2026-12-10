# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Validate typed external NPY fixture headers without loading model weights."""

import ast
import json
import hashlib
import math
from pathlib import Path
import struct


def checked_file(directory, name, dtype, count, finite_prefix=0):
    manifest = json.loads((Path(directory) / "provenance.json").read_text())
    if (
        manifest.get("format_version") != 1
        or not manifest.get("oracle")
        or not manifest.get("data_origin")
    ):
        raise ValueError(
            "External inputs require declared independent oracle and data origin"
        )
    path = (Path(directory) / (name + ".npy")).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if manifest.get("files", {}).get(name + ".npy") != digest.hexdigest():
        raise ValueError(f"{path}: provenance SHA256 mismatch")
    with path.open("rb") as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path}: not NPY")
        version = stream.read(2)
        if version == b"\x01\x00":
            size = struct.unpack("<H", stream.read(2))[0]
        elif version in (b"\x02\x00", b"\x03\x00"):
            size = struct.unpack("<I", stream.read(4))[0]
        else:
            raise ValueError(f"{path}: unsupported NPY version")
        if size > 65536:
            raise ValueError(f"{path}: oversized NPY header")
        header = ast.literal_eval(
            stream.read(size).decode("utf-8" if version[0] == 3 else "latin1")
        )
        if header != {"descr": dtype, "fortran_order": False, "shape": (count,)}:
            raise ValueError(f"{path}: expected flat C-order {dtype}[{count}]")
        width = int(dtype[2:])
        if finite_prefix:
            if dtype != "<f4" or not 0 <= finite_prefix <= count:
                raise ValueError(
                    "Finite prefix policy only supports in-range F32 values"
                )
            if not all(
                math.isfinite(v[0])
                for v in struct.iter_unpack("<f", stream.read(finite_prefix * 4))
            ):
                raise ValueError(f"{path}: active oracle/input values must be finite")
            stream.seek(-finite_prefix * 4, 1)
        if path.stat().st_size != stream.tell() + count * width:
            raise ValueError(f"{path}: truncated or oversized payload")
    return json.dumps(str(path))
