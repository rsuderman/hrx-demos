#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Whole-owner byte witnesses for periodic packed-row host initialization."""

from pathlib import Path
import sys


def generate(paths, destination):
    sys.path.insert(0, str(Path(paths["baseline_fixtures.py"]).parent))
    import baseline_fixtures as baseline

    h = baseline.load(paths["fixtures.py"], "row_copy_emission")
    sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
    prep = baseline.load(paths["preparation_subjects_fixtures.py"], "row_copy_checks")
    out = h.Emit()
    out.add("""target.decl @llm.platform.experts.wave32
kernel.def target(@llm.platform.experts.wave32) @rows.observe() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%data:buffer) {
  %zero = index.constant 0 : offset
  %view = buffer.view %data[%zero] : buffer -> view<1xi8>
  %value = view.load %view[0] : view<1xi8> -> i8
  view.store %value, %view[0] : i8, view<1xi8>
  kernel.return
}""")
    # Includes actual packed row tails, sub-vector lengths and empty channel sets.
    for size in (1, 15, 16, 17, 484, 748, 1530, 1584):
        name = f"rows.bytes{size}"
        columns, up_offset = 9, 7
        stride = columns * size + up_offset + 11
        total = 4 * stride + 23
        rows = {
            (expert, channel): bytes(
                (i * 37 + expert * 71 + channel * 43) % 256 for i in range(size)
            )
            for expert, channel in ((0, 0), (0, 3), (2, 1), (3, 2), (1, 12))
        }
        baseline.rows_initializer(
            out, name + ".write", rows, columns, stride, up_offset
        )
        # Independently enumerate every byte; untouched gaps retain poison.
        gold = bytearray([99] * total)
        for (expert, channel), wire in rows.items():
            for column in range(channel, columns, 4):
                begin = expert * stride + up_offset + column * size
                gold[begin : begin + size] = wire
        out.add(
            prep.scenario(
                name,
                [("data", "i8", total, 99)],
                {},
                {"data": bytes(gold)},
                "  kernel.launch @rows.observe(%data):(buffer)\n",
                initializers=f"  func.call @{name}.write(%data):(buffer)\n",
            )
        )
    # Complete periods exercise coarsening, sub-chunk/tail cases, sparse expert
    # regions and untouched prefix/inter-expert/suffix bytes. Both initializers
    # must independently match exactly the same complete byte owner.
    for columns in (0, 1, 63, 64, 65, 129):
        size, up_offset = 17, 7
        stride = columns * size + up_offset + 11
        total = 4 * stride + 23
        rows = {
            (expert, channel): bytes(
                (i * 37 + expert * 71 + channel * 43) % 256 for i in range(size)
            )
            for expert in (0, 2)
            for channel in range(4)
        }
        gold = bytearray([99] * total)
        for expert in (0, 2):
            for column in range(columns):
                begin = expert * stride + up_offset + column * size
                gold[begin : begin + size] = rows[expert, column % 4]
        for batch in (1, 64):
            name = f"rows.periodic{columns}.batch{batch}"
            baseline.rows_initializer(
                out, name + ".write", rows, columns, stride, up_offset, batch_rows=batch
            )
            out.add(
                prep.scenario(
                    name,
                    [("data", "i8", total, 99)],
                    {},
                    {"data": bytes(gold)},
                    "  kernel.launch @rows.observe(%data):(buffer)\n",
                    initializers=f"  func.call @{name}.write(%data):(buffer)\n",
                )
            )
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
