#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete packet parity for GDN norm/gate plus canonical Q8 preparation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from preparation_subjects_fixtures import bytes_of, scenario, bitwise_equal_kernel

HEADER = """
kernel.decl @qwen38_gdn_norm_gate_prefill(%rows:index) launch(%capacity:index,%epsilon:f32,%raw:buffer,%gamma:buffer,%z:buffer,%output:buffer)
kernel.decl @qwen38_gdn_norm_gate_q8_prefill(%rows:index) launch(%capacity:index,%epsilon:f32,%raw:buffer,%gamma:buffer,%z:buffer,%output:buffer)
kernel.decl @ggml_quantize_q8_1_x4_f32(%rows:index,%width:index) launch(%capacity:index,%width:index,%input:buffer,%output:buffer)
config.def @ggml.quantize_q8_1_x4.group_capacity = 32768 : index
"""


def emit(heads):
    width = heads * 128
    out = [HEADER, bitwise_equal_kernel("gdn.packet.equal")]
    for rows, capacity, count, zero in [
        (1, 1, 1, False),
        (1, 8, 0, False),
        (17, 32, 1, False),
        (17, 32, 17, False),
        (17, 32, 17, True),
    ]:
        name = f"gdn_packet_h{heads}_r{rows}_c{capacity}_n{count}_z{int(zero)}"
        elements = capacity * width
        packet_bytes = capacity * heads * 144
        raw = [0.0 if zero else (((i * 17) % 251) - 125) / 64 for i in range(elements)]
        z = [(((i * 11) % 137) - 68) / 32 for i in range(elements)]
        gamma = [0.75 + (i % 13) / 32 for i in range(128)]
        buffers = [
            ("raw", "f32", elements, "9.0"),
            ("gamma", "f32", 128, "5.0"),
            ("z", "f32", elements, "3.0"),
            ("count", "i32", 3, "0"),
            ("normalized", "f32", elements, "7.0"),
            ("old", "i8", packet_bytes, "73"),
            ("new", "i8", packet_bytes, "73"),
            ("equal", "i32", 256, "0"),
        ]
        inputs = {
            "raw": bytes_of(raw, "f"),
            "gamma": bytes_of(gamma, "f"),
            "z": bytes_of(z, "f"),
            "count": bytes_of([count, 0, 0], "i"),
        }
        constants = f"""  %R = index.constant {rows} : index
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %epsilon = scalar.constant 9.9999999747524271e-7 : f32
"""
        old = """  kernel.launch @qwen38_gdn_norm_gate_prefill[%R](%C,%epsilon,%raw,%gamma,%z,%normalized) : [index](index,f32,buffer,buffer,buffer,buffer)
  kernel.launch @ggml_quantize_q8_1_x4_f32[%R,%K](%C,%K,%normalized,%old) : [index,index](index,index,buffer,buffer)
"""
        new = """  kernel.launch @qwen38_gdn_norm_gate_q8_prefill[%R](%C,%epsilon,%raw,%gamma,%z,%new) : [index](index,f32,buffer,buffer,buffer,buffer)
"""
        compare = f"""  %B = index.constant {packet_bytes} : index
  kernel.launch @gdn.packet.equal[%B](%B,%old,%new,%equal) : [index](index,buffer,buffer,buffer)
"""
        out.append(
            scenario(
                name,
                buffers,
                inputs,
                {"equal": bytes_of([1] * 256, "i")},
                constants + old + new + compare,
                unchecked=("normalized", "old", "new"),
            )
        )
        if count == rows and not zero:
            for route, command in [("baseline", old), ("fused", new)]:
                out.append(
                    scenario(
                        name + "_" + route,
                        buffers,
                        inputs,
                        {},
                        constants + command,
                        benchmark=True,
                        unchecked=("normalized", "old", "new"),
                    )
                )
                if route == "baseline":
                    out.append(
                        f"check.benchmark<@{name}_baseline> @bench_{name}_baseline_control\n"
                    )
    return "\n".join(out)


if __name__ == "__main__":
    Path(sys.argv[3]).write_text(emit(int(sys.argv[2])))
