#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent frequency anchors, including positive powers beyond63."""

import math
from pathlib import Path
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bank(name, values):
    return (
        "global.rodata.def @frequency."
        + name
        + ' = bytes("'
        + b"".join(struct.pack("<f", v) for v in values).hex()
        + '")\n'
    )


x = [
    f32(v)
    for v in [
        -80,
        -64 * math.log(2),
        -3.3742074966430664,
        0,
        1,
        64 * math.log(2),
        79.999,
        80,
    ]
]
y = [f32(math.exp(v)) for v in x]
s = (
    bank("input", x)
    + bank("expected_data", y)
    + """template.decl @llm.attention.rope_frequency(%log_frequency:f32) -> (f32)
kernel.def @frequency.actual() {
 %one=index.constant 1 : index
 kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%input:buffer,%output:buffer) {
 %origin=index.constant 0 : offset
 %zero=index.constant 0 : index
 %one=index.constant 1 : index
 %size=index.constant 8 : index
 %values=buffer.view %input[%origin] : buffer -> view<8xf32>
 %out=buffer.view %output[%origin] : buffer -> view<8xf32>
 scf.for %i=[%zero to %size step %one] {
  %x=view.load %values[%i] : view<8xf32> -> f32
  %v=template.apply<@llm.attention.rope_frequency>(%x) : (f32)->(f32)
  view.store %v,%out[%i] : f32,view<8xf32>
 }
 kernel.return
}
command.def @frequency.command() launch(%input:buffer,%out:buffer) {
 kernel.launch @frequency.actual(%input,%out) : (buffer,buffer)
 command.return
}
func.def @frequency.expected(%unused:buffer,%output:buffer) {
 %origin=index.constant 0 : offset
 %zero=index.constant 0 : index
 %one=index.constant 1 : index
 %size=index.constant 8 : index
 %bank=global.load @frequency.expected_data : buffer
 %input=buffer.view %bank[%origin] : buffer -> view<8xf32>
 %out=buffer.view %output[%origin] : buffer -> view<8xf32>
 scf.for %i=[%zero to %size step %one] {
  %x=view.load %input[%i] : view<8xf32> -> f32
  view.store %x,%out[%i] : f32,view<8xf32>
 }
 func.return
}
func.def @frequency.init(%output:buffer) {
 %origin=index.constant 0 : offset
 %zero=index.constant 0 : index
 %one=index.constant 1 : index
 %size=index.constant 8 : index
 %bank=global.load @frequency.input : buffer
 %input=buffer.view %bank[%origin] : buffer -> view<8xf32>
 %out=buffer.view %output[%origin] : buffer -> view<8xf32>
 scf.for %i=[%zero to %size step %one] {
  %x=view.load %input[%i] : view<8xf32> -> f32
  view.store %x,%out[%i] : f32,view<8xf32>
 }
 func.return
}
check.scenario @frequency.rounded_exp {
 check.trial[1](%trial:index,%entropy:check.entropy) {
  %input=check.generate.fill value(99.0) : tensor<8xf32>
  check.generate<@frequency.init>(%input) : (tensor<8xf32>)->()
  %storage=check.generate.fill value(-77.0) : tensor<16xf32>
  %out=check.tensor.view %storage offset(16) : tensor<16xf32> -> tensor<8xf32>
  %prefix=check.tensor.view %storage offset(0) : tensor<16xf32> -> tensor<4xf32>
  %suffix=check.tensor.view %storage offset(48) : tensor<16xf32> -> tensor<4xf32>
  check.compare<@frequency.command,@frequency.expected>(%input,%out) : (tensor<8xf32>,tensor<8xf32>)->() {
   check.expect.bitwise actual(%input) expected(%input) : tensor<8xf32>
   check.expect.bitwise actual(%out) expected(%out) : tensor<8xf32>
   check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
   check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
  }
 }
 check.return
}
"""
)
Path(sys.argv[1]).write_text(s)
