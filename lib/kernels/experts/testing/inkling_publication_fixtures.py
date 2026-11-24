#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Family-private publication validity, source EOS and chronological slots."""

import importlib.util
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(values):
    return struct.pack("<" + "i" * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "publication_helpers")
    raw = load(paths["real_weight_fixtures.py"], "publication_raw")
    out = h.Emit()
    out.add("""config.def @inkling2_loop.publication.eos_id = 200006 : i32
kernel.decl @inkling2_loop_publish_epoch_id() launch(%epoch:buffer,%selected:buffer,%output:buffer)
kernel.decl @llm.inkling2.reset_selected() launch(%selected:buffer)
func.decl pure @llm.inkling2.physical_layer(%slot:index) -> (index)
kernel.def @inkling.slots() {
  %one=index.constant 1:index
  %slots=index.constant 48:index
  kernel.launch.config workgroups(%slots,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%output:buffer) {
  %s0=kernel.workgroup.id<x>:index
  %s=index.assume %s0 [range(%s0,0,47)]:index
  %p=func.call pure @llm.inkling2.physical_layer(%s):(index) -> (index)
  %p32=index.cast %p:index to i32
  %o=index.constant 0:offset
  %v=buffer.view %output[%o]:buffer -> view<48xi32>
  view.store %p32,%v[%s]:i32,view<48xi32>
  kernel.return
}""")
    for i, (winner, flag, count, slot, reset) in enumerate(
        [
            (42, 1, 1, 7, False),
            (200006, 1, 1, 15, False),
            (200010, 1, 1, 0, False),
            (42, 0, 1, 7, False),
            (42, 2, 1, 7, False),
            (42, 1, 0, 7, False),
            (42, 1, 2, 7, False),
            (42, 1, 1, -1, False),
            (42, 1, 1, 16, False),
            (-123456, 1, 1, 7, True),
        ]
    ):
        name = f"inkling_publication_{i}"
        epoch = [99] * 516
        epoch[2], epoch[3], epoch[7], epoch[515] = (
            count,
            0 if reset else 1,
            slot,
            7000123,
        )
        private = [winner, flag, 123, 456]
        expected_private = [0] * 4 if reset else private
        expected = [-99] * 16
        if not reset and flag == 1 and count == 1 and 0 <= slot < 16:
            expected[slot] = 7000123 if winner == 200006 else winner
        for key, values in {
            "epoch": epoch,
            "selected": private,
            "expected_selected": expected_private,
            "reference": expected,
        }.items():
            raw.blob_initializer(out, name + "." + key, [(0, packed(values))])
        args = ["epoch", "selected", "output"]
        out.func(name + ".init", args)
        for key in args[:2]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(
            f"  func.call @{name}.expected_selected(%selected):(buffer)\n  func.call @{name}.reference(%output):(buffer)"
        )
        out.end()
        body = (
            "  kernel.launch @llm.inkling2.reset_selected(%selected):(buffer)\n"
            if reset
            else ""
        )
        body += "  kernel.launch @inkling2_loop_publish_epoch_id(%epoch,%selected,%output):(buffer,buffer,buffer)"
        out.command(name + ".actual", args, body)
        out.scenario(
            name,
            [
                ("epoch", 516, "i32", 99),
                ("selected", 4, "i32", 99),
                ("output", 16, "i32", -99),
            ],
            ["selected", "output"],
        )
    raw.blob_initializer(
        out,
        "slots.reference",
        [(0, packed(list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))))],
    )
    out.func("slots.expected", ["output"])
    out.add("  func.call @slots.reference(%output):(buffer)")
    out.end()
    out.command(
        "slots.actual", ["output"], "  kernel.launch @inkling.slots(%output):(buffer)"
    )
    out.scenario("slots", [("output", 48, "i32", -99)], ["output"], init=False)
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
