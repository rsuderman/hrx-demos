#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Actual generated ordinary roots preserve deployment state across phases."""

import importlib.util
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    h = load(sys.argv[1], "helpers")
    raw = load(sys.argv[2], "raw")
    T = int(sys.argv[3])
    base = 768 + 4 * max(T, 129)
    out = h.Emit()
    out.add(
        f"config.def @decode_fixture.capacity = {T} : index\nconfig.def @loomify.serving.token_capacity = {T} : index\nconfig.def @decode_fixture.cache_base = {base} : offset"
    )
    root = "generated.decode_fixture_epoch"
    decode = "generated.decode_fixture_decode_epoch"
    sig = "(%parameters:buffer,%residual:buffer,%epoch:buffer,%rows:buffer,%state:buffer,%input_ids:buffer,%output_ids:buffer)"
    for name in (root, decode):
        out.add("command.decl @" + name + "() launch" + sig)
    aa = ["parameters", "residual", "epoch", "rows", "state", "input_ids", "output_ids"]
    raw.blob_initializer(out, "shell.epoch", [(0, struct.pack("<3i", 1, 37, 0))])
    raw.blob_initializer(out, "shell.state", [(0, bytes(4096))])
    raw.blob_initializer(
        out,
        "shell.expected_state",
        [
            (0, bytes(base)),
            (base, struct.pack("<5i", 4, T, 1, T, 1)),
            (base + 20, bytes(4096 - base - 20)),
        ],
    )
    raw.blob_initializer(
        out, "shell.expected_output", [(0, struct.pack("<4i", 1, 4, base, 37))]
    )
    out.func("shell.init", aa)
    out.add(
        "  func.call @shell.epoch(%epoch):(buffer)\n  func.call @shell.state(%state):(buffer)"
    )
    out.end()
    out.func("shell.expected", aa)
    out.add(
        "  func.call @shell.expected_state(%state):(buffer)\n  func.call @shell.expected_output(%output_ids):(buffer)"
    )
    out.end()
    args = ", ".join("%" + a for a in aa)
    types = ", ".join(["buffer"] * 7)
    out.command(
        "shell.actual",
        aa,
        "\n".join(
            f"  command.launch @{r}({args}):({types})"
            for r in (root, decode, root, decode)
        ),
    )
    # State has exact-byte checks; F32-sized output guards apply to i32 equally.
    out.scenario(
        "shell",
        [
            (
                a,
                1024 if a == "state" else 12 if a == "epoch" else 4,
                "i32" if a in ("output_ids", "state") else "i8",
                -99 if a == "output_ids" else 0,
            )
            for a in aa
        ],
        ["state", "output_ids"],
    )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
