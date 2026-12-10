#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exact selected-row normalization/packet witnesses, no captured GPU oracle."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from preparation_subjects_fixtures import bytes_of, scenario, bitwise_equal_kernel


def emit(width):
    out = [
        f"""
config.def @loomify.model.hidden_size = {width} : index
config.def @qwen.model.hidden_row_bytes = {width*4} : index
config.def @qwen.model.hidden_divisor = {float(width)} : f32
config.def @ggml.quantize_q8_1_x4.group_capacity = {width//128} : index
kernel.decl @qwen38_output_normalize_spans(%outputs:index) launch(%epoch:buffer,%epsilon:f32,%input:buffer,%gamma:buffer,%output:buffer)
kernel.decl @qwen38_output_normalize_q8() launch(%epoch:buffer,%epsilon:f32,%input:buffer,%gamma:buffer,%output:buffer)
kernel.decl @ggml_quantize_q8_1_x4_f32(%rows:index,%width:index) launch(%rows:index,%width:index,%input:buffer,%output:buffer)
""",
        bitwise_equal_kernel("head.packet.equal"),
    ]
    for selected, count, zero in [
        (0, 1, False),
        (511, 1, False),
        (-991, 0, False),
        (511, 1, True),
    ]:
        name = f"head_packet_k{width}_s{max(selected,0)}_n{count}_z{int(zero)}"
        packet_bytes = width // 128 * 144
        buffers = [
            ("input", "f32", 512 * width, "nan"),
            ("gamma", "f32", width, "3.0"),
            ("epoch", "i32", 1048, "0"),
            ("normalized", "f32", width, "7.0"),
            ("old", "i8", packet_bytes, "73"),
            ("new", "i8", packet_bytes, "73"),
            ("equal", "i32", 256, "0"),
        ]
        epoch = [0] * 1048
        epoch[2] = count
        epoch[323] = selected
        inputs = {
            "gamma": bytes_of([0.75 + (i % 13) / 32 for i in range(width)], "f"),
            "epoch": bytes_of(epoch, "i"),
        }
        init = ""
        if count:
            init = f"""  %o = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %K = index.constant {width} : index
  %r = index.constant {selected} : index
  %m = index.constant 251 : index
  %mul = index.constant 17 : index
  %bias = scalar.constant 125.0 : f32
  %scale = scalar.constant 0.015625 : f32
  %v = buffer.view %input[%o] : buffer -> view<512x{width}xf32>
  scf.for %i = [%zero to %K step %one] {{
    %product = index.mul %i, %mul : index
    %code = index.rem %product, %m : index
    %code32 = index.cast %code : index to i32
    %raw = scalar.uitofp %code32 : i32 to f32
    %signed = scalar.subf %raw, %bias : f32
    %value = scalar.mulf %signed, %scale : f32
    %stored = scalar.constant 0.0 : f32
    view.store {'%stored' if zero else '%value'}, %v[%r,%i] : f32, view<512x{width}xf32>
  }}
"""
        constants = f"""  %one = index.constant 1 : index
  %K = index.constant {width} : index
  %epsilon = scalar.constant 9.9999999747524271e-7 : f32
"""
        old = """  kernel.launch @qwen38_output_normalize_spans[%one](%epoch,%epsilon,%input,%gamma,%normalized) : [index](buffer,f32,buffer,buffer,buffer)
  kernel.launch @ggml_quantize_q8_1_x4_f32[%one,%K](%one,%K,%normalized,%old) : [index,index](index,index,buffer,buffer)
"""
        new = """  kernel.launch @qwen38_output_normalize_q8(%epoch,%epsilon,%input,%gamma,%new) : (buffer,f32,buffer,buffer,buffer)
"""
        compare = f"""  %B = index.constant {packet_bytes} : index
  kernel.launch @head.packet.equal[%B](%B,%old,%new,%equal) : [index](index,buffer,buffer,buffer)
"""
        out.append(
            scenario(
                name,
                buffers,
                inputs,
                {"equal": bytes_of([1] * 256, "i")},
                constants + old + new + compare,
                initializers=init,
                unchecked=("normalized", "old", "new"),
            )
        )
        if selected == 0:
            for route, command in [("baseline", old), ("fused", new)]:
                out.append(
                    scenario(
                        name + "_" + route,
                        buffers,
                        inputs,
                        {},
                        constants + command,
                        benchmark=True,
                        initializers=init,
                        unchecked=("normalized", "old", "new"),
                    )
                )
            out.append(
                f"check.benchmark<@{name}_baseline> @bench_{name}_baseline_control\n"
            )
    return "\n".join(out)


if __name__ == "__main__":
    Path(sys.argv[3]).write_text(emit(int(sys.argv[2])))
