#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exact complete-packet comparison against original RMS plus preparation."""

from pathlib import Path
import struct
import sys
from preparation_subjects_fixtures import (
    HEADER,
    bytes_of,
    scenario,
    bitwise_equal_kernel,
)
from canonical_fixtures import fixture_config

EXTRA = """
kernel.decl @llm.decoder.rmsnorm_active(%rows:index,%width:index) launch(%rows:index,%width:index,%epsilon:f32,%count:buffer,%input:buffer,%gamma:buffer,%output:buffer)
kernel.decl @llm.projection.rmsnorm_scaled_f16(%capacity:index,%padded:index,%width:index) launch(%capacity:index,%padded:index,%width:index,%origin:offset,%epsilon:f32,%count:buffer,%input:buffer,%gamma:buffer,%scales:buffer,%output:buffer)
"""


def emit():
    out = [
        fixture_config(),
        HEADER,
        EXTRA,
        bitwise_equal_kernel("normalization.packet.equal"),
    ]
    cases = [
        (1, 256, 1),
        (17, 1024, 0),
        (17, 1024, 1),
        (17, 1024, 16),
        (17, 1024, 17),
        (17, 1024, -1),
        (17, 1024, 18),
        (17, 256, 64),
        (17, 256, 65),
        (17, 8192, 17),
        (129, 256, 129),
        (129, 256, 130),
        (129, 256, 192),
        (129, 256, 193),
        (65, 2048, 64),
        (65, 2048, 65),
        (128, 1024, 128),
    ]
    for rows, width, active in cases:
        padded = (rows + 63) // 64 * 64
        name = (
            f"norm_packet_c{rows}_k{width}_a{'m'+str(-active) if active<0 else active}"
        )
        values = [
            (
                (((i * 17) % 127) - 63) / 32
                if 0 <= i // width < active <= rows
                else float("nan")
            )
            for i in range(rows * width)
        ]
        gamma = [0.75 + (i % 13) / 32 for i in range(width)]
        buffers = [
            ("input", "f32", rows * width, "nan"),
            ("gamma", "f32", width, "0.0"),
            ("count", "i32", 3, "0"),
            ("normalized", "f32", rows * width, "9.0"),
            ("old", "f16", padded * width, "7.0"),
            ("new", "f16", padded * width, "7.0"),
            ("os", "f32", padded * 2, "5.0"),
            ("ns", "f32", padded * 2, "5.0"),
            ("pf", "i32", 256, "0"),
            ("sf", "i32", 256, "0"),
        ]
        command = f"""  %C = index.constant {rows} : index
  %P = index.constant {padded} : index
  %K = index.constant {width} : index
  %o = index.constant 0 : offset
  %epsilon = scalar.constant 9.9999999747524271e-7 : f32
  kernel.launch @llm.decoder.rmsnorm_active[%C,%K](%C,%K,%epsilon,%count,%input,%gamma,%normalized) : [index,index](index,index,f32,buffer,buffer,buffer,buffer)
  kernel.launch @llm.projection.prepare_scaled_f16[%C,%P,%K](%C,%P,%K,%o,%count,%normalized,%os,%old) : [index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)
  kernel.launch @llm.projection.rmsnorm_scaled_f16[%C,%P,%K](%C,%P,%K,%o,%epsilon,%count,%input,%gamma,%ns,%new) : [index,index,index](index,index,index,offset,f32,buffer,buffer,buffer,buffer,buffer)
  %packet_bytes = index.constant {padded*width*2} : index
  %scale_bytes = index.constant {padded*8} : index
  kernel.launch @normalization.packet.equal[%packet_bytes](%packet_bytes,%old,%new,%pf) : [index](index,buffer,buffer,buffer)
  kernel.launch @normalization.packet.equal[%scale_bytes](%scale_bytes,%os,%ns,%sf) : [index](index,buffer,buffer,buffer)
"""
        out.append(
            scenario(
                name,
                buffers,
                {
                    "input": bytes_of(values, "f"),
                    "gamma": bytes_of(gamma, "f"),
                    "count": bytes_of([active, 713, -941], "i"),
                },
                {"pf": bytes_of([1] * 256, "i"), "sf": bytes_of([1] * 256, "i")},
                command,
                unchecked=("normalized", "old", "new", "os", "ns"),
            )
        )
    return "\n".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
