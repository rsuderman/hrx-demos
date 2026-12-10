#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Device count transitions exercise zero-X and indirect producer ordering."""

import importlib.util
from pathlib import Path
import sys

HEADER = """func.decl pure @llm.experts.selected_launch_count(%groups:index,%M:index,%minimum:index,%large:i1,%active:i32) -> (index)
kernel.def @selection.count(%value:i32) {
  %one=index.constant 1:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%value:i32,%count:buffer,%large_marker:buffer,%small_marker:buffer) {
  %zero=index.constant 0:offset
  %packet=buffer.view %count[%zero]:buffer -> view<3xi32>
  %large_out=buffer.view %large_marker[%zero]:buffer -> view<1xi32>
  %small_out=buffer.view %small_marker[%zero]:buffer -> view<1xi32>
  %poison=scalar.constant -991:i32
  view.store %value,%packet[0]:i32,view<3xi32>
  view.store %poison,%large_out[0]:i32,view<1xi32>
  view.store %poison,%small_out[0]:i32,view<1xi32>
  kernel.return
}
kernel.def @selection.probe(%M:index,%minimum:index,%large:i1,%count:buffer) {
  %one=index.constant 1:index
  %origin=index.constant 0:offset
  %packet=buffer.view %count[%origin]:buffer -> view<3xi32>
  %active=view.load %packet[0]:view<3xi32> -> i32
  %x0=func.call pure @llm.experts.selected_launch_count(%one,%M,%minimum,%large,%active):(index,index,index,i1,i32) -> (index)
  %x=index.assume %x0 [range(%x0,0,1)]:index
  kernel.launch.config workgroups(%x,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%value:i32,%marker:buffer) {
  %zero=index.constant 0:offset
  %out=buffer.view %marker[%zero]:buffer -> view<1xi32>
  view.store %value,%out[0]:i32,view<1xi32>
  kernel.return
}
kernel.def @selection.record(%at:index) {
  %one=index.constant 1:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%at:index,%large_marker:buffer,%small_marker:buffer,%history:buffer) {
  %zero=index.constant 0:offset
  %large_input=buffer.view %large_marker[%zero]:buffer -> view<1xi32>
  %small_input=buffer.view %small_marker[%zero]:buffer -> view<1xi32>
  %output=buffer.view %history[%zero]:buffer -> view<28xi32>
  %two=index.constant 2:index
  %one=index.constant 1:index
  %large_at=index.mul %at,%two:index
  %small_at=index.add %large_at,%one:index
  %large_value=view.load %large_input[0]:view<1xi32> -> i32
  %small_value=view.load %small_input[0]:view<1xi32> -> i32
  view.store %large_value,%output[%large_at]:i32,view<28xi32>
  view.store %small_value,%output[%small_at]:i32,view<28xi32>
  kernel.return
}
"""


def generate(paths, destination):
    helper = Path(paths["preparation_subjects_fixtures.py"])
    sys.path.insert(0, str(helper.parent))
    spec = importlib.util.spec_from_file_location("selection_prep", helper)
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    text = [HEADER]
    for capacity, minimum in (
        (1, 64),
        (16, 17),
        (17, 17),
        (32, 32),
        (64, 64),
        (128, 64),
    ):
        counts = (0, 1, 8, 16, 17, 31, 32, 63, 64, 65, capacity, capacity + 1, -1, 17)
        eligible = [minimum <= n <= capacity for n in counts]
        expected = [v for big in eligible for v in ((1, -991) if big else (-991, 2))]
        command = f"  %M=index.constant {capacity}:index\n  %minimum=index.constant {minimum}:index\n  %large=scalar.constant true:i1\n  %small=scalar.constant false:i1\n  %large_value=scalar.constant 1:i32\n  %small_value=scalar.constant 2:i32\n"
        for step, count in enumerate(counts):
            command += f"  %n{step}=scalar.constant {count}:i32\n  %at{step}=index.constant {step}:index\n"
            command += f"  kernel.launch @selection.count[%n{step}](%n{step},%count,%large_marker,%small_marker):[i32](i32,buffer,buffer,buffer)\n"
            command += "  kernel.launch @selection.probe[%M,%minimum,%large,%count](%large_value,%large_marker):[index,index,i1,buffer](i32,buffer)\n"
            command += "  kernel.launch @selection.probe[%M,%minimum,%small,%count](%small_value,%small_marker):[index,index,i1,buffer](i32,buffer)\n"
            command += f"  kernel.launch @selection.record[%at{step}](%at{step},%large_marker,%small_marker,%history):[index](index,buffer,buffer,buffer)\n"
        text.append(
            prep.scenario(
                f"grouped_selection_m{capacity}_minimum{minimum}",
                [
                    ("count", "i32", 3, -17),
                    ("large_marker", "i32", 1, -991),
                    ("small_marker", "i32", 1, -991),
                    ("history", "i32", 28, -991),
                ],
                {},
                {
                    "count": prep.bytes_of([counts[-1], -17, -17], "i"),
                    "large_marker": prep.bytes_of([expected[-2]], "i"),
                    "small_marker": prep.bytes_of([expected[-1]], "i"),
                    "history": prep.bytes_of(expected, "i"),
                },
                command,
            )
        )
    Path(destination).write_text("\n".join(text))


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
