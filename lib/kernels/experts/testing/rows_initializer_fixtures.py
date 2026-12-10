#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent whole-owner byte witnesses for device and CPU row setup."""

from pathlib import Path
import sys


def generate(paths, destination):
    sys.path.insert(0, str(Path(paths["baseline_fixtures.py"]).parent))
    import baseline_fixtures as baseline

    h = baseline.load(paths["fixtures.py"], "row_copy_emission")
    sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
    prep = baseline.load(paths["preparation_subjects_fixtures.py"], "row_copy_checks")
    out = h.Emit()
    out.add(baseline.rows_kernel())
    out.add("""kernel.def @rows.observe() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%data:buffer) {
  %zero = index.constant 0 : offset
  %view = buffer.view %data[%zero] : buffer -> view<1xi8>
  %value = view.load %view[0] : view<1xi8> -> i8
  view.store %value, %view[0] : i8, view<1xi8>
  kernel.return
}""")
    cases = []
    for size in (1, 15, 16, 17, 484, 748, 1530, 1584):
        columns, up_offset = 9, 7
        stride = columns * size + up_offset + 11
        rows = {
            (expert, channel): bytes(
                (i * 37 + expert * 71 + channel * 43) % 256 for i in range(size)
            )
            for expert, channel in ((0, 0), (0, 3), (2, 1), (3, 2), (1, 12))
        }
        cases.append(
            (f"bytes{size}", rows, columns, stride, up_offset, 4 * stride + 23)
        )
    for columns in (0, 1, 63, 64, 65, 129):
        size, up_offset = 17, 7
        stride = columns * size + up_offset + 11
        rows = {
            (expert, channel): bytes(
                (i * 37 + expert * 71 + channel * 43) % 256 for i in range(size)
            )
            for expert in (0, 2)
            for channel in range(4)
        }
        cases.append(
            (f"periodic{columns}", rows, columns, stride, up_offset, 4 * stride + 23)
        )
    cases += [
        # Different row sizes overlap within an expert: later recipes win.
        (
            "overlap",
            {(0, 0): bytes(range(17)), (0, 1): b"abcde", (1, 0): b"XY"},
            9,
            13,
            7,
            200,
        ),
        ("empty", {}, 9, 200, 7, 240),
        ("zero_bytes", {(0, 0): b"", (0, 1): b"abc"}, 5, 200, 7, 240),
    ]
    for suffix, rows, columns, stride, up_offset, total in cases:
        name = "rows." + suffix
        setup = baseline.rows_initializer(
            out,
            name + ".write",
            rows,
            columns,
            stride,
            up_offset,
            destination="data",
            extent=total,
        )
        # Enumerate from the original recipe, independently of packed descriptors
        # and both implementations. Check every gap, alias and poisoned byte.
        gold = bytearray([99] * total)
        for (expert, channel), wire in rows.items():
            for column in range(channel, columns, 4):
                begin = expert * stride + up_offset + column * len(wire)
                gold[begin : begin + len(wire)] = wire
        for mode in ("device", "reference"):
            out.add(
                prep.scenario(
                    name + "." + mode,
                    [("data", "i8", total, 99)] + setup.buffers,
                    setup.inputs,
                    {"data": bytes(gold)},
                    (setup.command if mode == "device" else "")
                    + "  kernel.launch @rows.observe(%data):(buffer)\n",
                    initializers=setup.expected if mode == "reference" else "",
                )
            )
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
