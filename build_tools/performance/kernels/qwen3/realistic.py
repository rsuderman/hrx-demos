#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""External NPY attention fixtures with independently supplied full-bank goldens."""

from pathlib import Path
import sys
import struct

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from npy_inputs import checked_file


def module(directory):
    text = """// Existing baseline and compact subjects retain all required padding work.
command.decl @decoder.padding.baseline() launch(%epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer)
command.decl @decoder.padding.compact() launch(%epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer)
func.def @qwen3.golden(%epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer, %golden: buffer) {
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant 262144 : index
  %src = buffer.view %golden[%origin] : buffer -> view<262144xf32>
  %dst = buffer.view %output[%origin] : buffer -> view<262144xf32>
  scf.for %i = [%zero to %end step %one] {
    %v = view.load %src[%i] : view<262144xf32> -> f32
    view.store %v, %dst[%i] : f32, view<262144xf32>
  }
  func.return
}
"""
    args = "%epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer, %golden: buffer"
    for route in ("baseline", "compact"):
        text += f"command.def @qwen3.realistic.{route}() launch({args}) {{\n  command.launch @decoder.padding.{route}(%epoch, %map, %query, %cache, %output) : (buffer, buffer, buffer, buffer, buffer)\n  command.return\n}}\n"
    fields = {
        "epoch": ("<i4", 12),
        "map": ("<i4", 8),
        "query": ("<f4", 262144),
        "cache": ("<f2", 1048592),
        "golden": ("<f4", 262144),
    }
    types = "tensor<12xi32>, tensor<8xi32>, tensor<262144xf32>, tensor<1048592xf16>, tensor<262144xf32>, tensor<262144xf32>"
    for length in (128, 191, 254):
        root = Path(directory) / f"ctx{length}"
        for route in ("baseline", "compact"):
            name = f"qwen3.realistic.ctx{length}.{route}"
            text += f"check.scenario @{name} {{\n  check.trial[1](%trial: index, %entropy: check.entropy) {{\n"
            for field, (dtype, count) in fields.items():
                typ = {"<i4": "i32", "<f4": "f32", "<f2": "f16"}[dtype]
                path = checked_file(
                    root,
                    field,
                    dtype,
                    count,
                    count if field == "golden" else 2048 if field == "query" else 0,
                )
                if field in ("epoch", "map"):
                    # Header validation above establishes a flat contiguous I32 payload.
                    payload = (root / (field + ".npy")).read_bytes()[-count * 4 :]
                    values = struct.unpack("<" + "i" * count, payload)
                    if field == "epoch" and values[3:5] != (1, length - 1):
                        raise ValueError(
                            "External epoch must select one active query at the named context"
                        )
                    if field == "map" and sorted(values[2:6]) != [0, 1, 2, 3]:
                        raise ValueError(
                            "External map must permute the four qualified physical pages"
                        )
                text += f"    %{field} = check.file.read.npy path({path}) : tensor<{count}x{typ}>\n"
            text += """    %owner = check.generate.fill value(123.5) : tensor<262152xf32>
    %output = check.tensor.view %owner offset(16) : tensor<262152xf32> -> tensor<262144xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<262152xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset(1048592) : tensor<262152xf32> -> tensor<4xf32>
    %active = check.tensor.view %output offset(0) : tensor<262144xf32> -> tensor<2048xf32>
    %inactive = check.tensor.view %output offset(8192) : tensor<262144xf32> -> tensor<260096xf32>
"""
            text += f"    check.compare<@qwen3.realistic.{route}, @qwen3.golden>(%epoch, %map, %query, %cache, %output, %golden) : ({types}) -> () {{\n"
            text += """      check.expect.approximate actual(%active) expected(%active) atol(0.00001) rtol(0.0) nan(same) : tensor<2048xf32>, tensor<2048xf32>
      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<260096xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
"""
            for field, (dtype, count) in fields.items():
                typ = {"<i4": "i32", "<f4": "f32", "<f2": "f16"}[dtype]
                text += f"      check.expect.bitwise actual(%{field}) expected(%{field}) : tensor<{count}x{typ}>\n"
            text += "    }\n  }\n  check.return\n}\n"
            text += f"check.benchmark<@{name}> @qwen3.realistic.ctx{length}.{route}.benchmark\n"
    return text


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: realistic.py EXTERNAL_DATA_DIRECTORY OUTPUT.loom")
    Path(sys.argv[2]).write_text(module(sys.argv[1]))
