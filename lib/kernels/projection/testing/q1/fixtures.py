#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent Q1 bit/half/gather anchors; no production decoder as oracle."""

from pathlib import Path
import struct
import sys

# Explicit half->single anchors are independent integer facts, including -0.
SCALES = (
    (0x0000, 0x00000000),
    (0x8000, 0x80000000),
    (0x0001, 0x33800000),
    (0x03FF, 0x387FC000),
    (0x0400, 0x38800000),
    (0x3C00, 0x3F800000),
    (0xBC00, 0xBF800000),
    (0x7BFF, 0x477FE000),
)
blocks = []
for bit in range(128):
    payload = bytearray(16)
    payload[bit // 8] = 1 << (bit % 8)
    # A one-hot logical sign vector, never derived through the owned decoder.
    blocks.append(
        (
            0x3C00,
            bytes(payload),
            [0x3F800000 if j == bit else 0xBF800000 for j in range(128)],
        )
    )
for half, single in SCALES:
    for byte in (0x00, 0xFF, 0x55, 0xAA):
        logical = [
            single ^ (0 if (byte >> (j % 8)) & 1 else 0x80000000) for j in range(128)
        ]
        blocks.append((half, bytes([byte]) * 16, logical))
assert len(blocks) == 160
wire = b"".join(struct.pack("<H", half) + payload for half, payload, _ in blocks)
expected = b"".join(
    struct.pack("<I", word) for _, _, values in blocks for word in values
)
assert len(wire) == 160 * 18 and len(expected) == 160 * 128 * 4
text = ["// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"]
text += [
    f'global.rodata.def @q1_fixture.wire = bytes("{wire.hex()}")\n',
    f'global.rodata.def @q1_fixture.expected = bytes("{expected.hex()}")\n',
]
text.append(
    """func.decl @ggml_q1_0_values32(%w:buffer,%origin:offset,%quarter:index) -> (vector<32xf32>)
template.decl @llm.token_embedding_q1_0_f32.row(%hidden:index,%token:i32,%origin:offset,%weight:buffer,%output:buffer)
kernel.def @q1_fixture.decode() {
 %four = index.constant 4 : index
 %blocks = index.constant 160 : index
 %one = index.constant 1 : index
 kernel.launch.config workgroups(%four,%blocks,%one) workgroup_size(%one,%one,%one) : index
} launch(%weight:buffer,%output:buffer) {
 %quarter = kernel.workgroup.id<x> : index
 %block = kernel.workgroup.id<y> : index
 %stride = index.constant 18 : offset
 %origin = index.scale %block,%stride : index,offset -> offset
 %values = func.call @ggml_q1_0_values32(%weight,%origin,%quarter) : (buffer,offset,index) -> (vector<32xf32>)
 %zero = index.constant 0 : offset
 %width = index.constant 128 : index
 %size = index.constant 32 : index
 %row = index.mul %block,%width : index
 %col = index.mul %quarter,%size : index
 %at = index.add %row,%col : index
 %out = buffer.view %output[%zero] : buffer -> view<20480xf32>
 vector.store %values,%out[%at] : vector<32xf32>,view<20480xf32>
 kernel.return
}
func.def @q1_fixture.init(%weight:buffer) {
 %data = global.load @q1_fixture.wire : buffer
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant 2880 : index
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<2880xi8>
 %dst = buffer.view %weight[%origin] : buffer -> view<2880xi8>
 scf.for %i = [%zero to %n step %one] {
  %v = view.load %src[%i] : view<2880xi8> -> i8
  view.store %v,%dst[%i] : i8,view<2880xi8>
 }
 func.return
}
func.def @q1_fixture.expected_decode(%weight:buffer,%output:buffer) {
 %data = global.load @q1_fixture.expected : buffer
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant 20480 : index
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<20480xi32>
 %dst = buffer.view %output[%origin] : buffer -> view<20480xi32>
 scf.for %i = [%zero to %n step %one] {
  %v = view.load %src[%i] : view<20480xi32> -> i32
  view.store %v,%dst[%i] : i32,view<20480xi32>
 }
 func.return
}
command.def @q1_fixture.actual_decode() launch(%weight:buffer,%output:buffer) {
 kernel.launch @q1_fixture.decode[](%weight,%output) : [](buffer,buffer)
 command.return
}
check.scenario @q1_fixture.decode_case {
 check.trial[1](%trial:index,%entropy:check.entropy) {
  %owner = check.generate.fill value(83) : tensor<2912xi8>
  %weight = check.tensor.view %owner offset(16) : tensor<2912xi8> -> tensor<2880xi8>
  check.generate<@q1_fixture.init>(%weight) : (tensor<2880xi8>) -> ()
  %outowner = check.generate.fill value(-99.0) : tensor<20488xf32>
  %out = check.tensor.view %outowner offset(16) : tensor<20488xf32> -> tensor<20480xf32>
  check.compare<@q1_fixture.actual_decode,@q1_fixture.expected_decode>(%weight,%out) : (tensor<2880xi8>,tensor<20480xf32>) -> () {
   check.expect.bitwise actual(%owner) expected(%owner) : tensor<2912xi8>
   check.expect.bitwise actual(%outowner) expected(%outowner) : tensor<20488xf32>
  }
 }
 check.return
}
"""
)
text.append("""
kernel.def @q1_fixture.gather() {
 %five = index.constant 5 : index
 %one = index.constant 1 : index
 %threads = index.constant 256 : index
 kernel.launch.config workgroups(%five,%one,%one) workgroup_size(%threads,%one,%one) : index
} launch(%weight:buffer,%output:buffer) {
 %row = kernel.workgroup.id<x> : index
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %two = index.constant 2 : index
 %three = index.constant 3 : index
 %id0 = scalar.constant 0 : i32
 %id1 = scalar.constant 63 : i32
 %id2 = scalar.constant 64 : i32
 %id3 = scalar.constant 76 : i32
 %id4 = scalar.constant 79 : i32
 %a = index.cmp eq,%row,%zero : index
 %b = index.cmp eq,%row,%one : index
 %c = index.cmp eq,%row,%two : index
 %d = index.cmp eq,%row,%three : index
 %t3 = scf.select %d,%id3,%id4 : i32
 %t2 = scf.select %c,%id2,%t3 : i32
 %t1 = scf.select %b,%id1,%t2 : i32
 %token = scf.select %a,%id0,%t1 : i32
 %stride = index.constant 1024 : offset
 %guard = index.constant 16 : offset
 %add = index.scale %row,%stride : index,offset -> offset
 %origin = index.add %add,%guard : offset
 %hidden = index.constant 256 : index
 template.apply<@llm.token_embedding_q1_0_f32.row>(%hidden,%token,%origin,%weight,%output) : (index,i32,offset,buffer,buffer)
 kernel.return
}
func.def @q1_fixture.expected_gather(%weight:buffer,%output:buffer) {
 %data = global.load @q1_fixture.expected : buffer
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<20480xi32>
 %outorigin = index.constant 16 : offset
 %out = buffer.view %output[%outorigin] : buffer -> view<1280xi32>
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %width = index.constant 256 : index
""")
for row, token in enumerate((0, 63, 64, 76, 79)):
    text.append(f""" %src{row} = index.constant {token*256} : index
 %dst{row} = index.constant {row*256} : index
 scf.for %i = [%zero to %width step %one] {{
  %a = index.add %src{row},%i : index
  %b = index.add %dst{row},%i : index
  %v = view.load %src[%a] : view<20480xi32> -> i32
  view.store %v,%out[%b] : i32,view<1280xi32>
 }}
""")
text.append(""" func.return
}
command.def @q1_fixture.actual_gather() launch(%weight:buffer,%output:buffer) {
 kernel.launch @q1_fixture.gather[](%weight,%output) : [](buffer,buffer)
 command.return
}
check.scenario @q1_fixture.gather_case {
 check.trial[1](%trial:index,%entropy:check.entropy) {
  %owner = check.generate.fill value(83) : tensor<2912xi8>
  %weight = check.tensor.view %owner offset(16) : tensor<2912xi8> -> tensor<2880xi8>
  check.generate<@q1_fixture.init>(%weight) : (tensor<2880xi8>) -> ()
  %out = check.generate.fill value(-99.0) : tensor<1288xf32>
  check.compare<@q1_fixture.actual_gather,@q1_fixture.expected_gather>(%weight,%out) : (tensor<2880xi8>,tensor<1288xf32>) -> () {
   check.expect.bitwise actual(%owner) expected(%owner) : tensor<2912xi8>
   check.expect.bitwise actual(%out) expected(%out) : tensor<1288xf32>
  }
 }
 check.return
}
""")

special_wire = b"".join(
    struct.pack("<H", h) + bytes([0xAA]) * 16 for h in (0x7C00, 0xFC00, 0x7E01, 0xFE55)
)
special_expected = struct.pack(
    "<16i", *[value for value in (-1, 1, 2, 2) for _ in range(4)]
)
text.append(
    f'global.rodata.def @q1_fixture.special_wire = bytes("{special_wire.hex()}")\n'
)
text.append(
    f'global.rodata.def @q1_fixture.special_expected = bytes("{special_expected.hex()}")\n'
)
text.append("""
kernel.def @q1_fixture.classify() {
 %four = index.constant 4 : index
 %one = index.constant 1 : index
 kernel.launch.config workgroups(%four,%four,%one) workgroup_size(%one,%one,%one) : index
} launch(%weight:buffer,%output:buffer) {
 %quarter = kernel.workgroup.id<x> : index
 %block = kernel.workgroup.id<y> : index
 %stride = index.constant 18 : offset
 %origin = index.scale %block,%stride : index,offset -> offset
 %values = func.call @ggml_q1_0_values32(%weight,%origin,%quarter) : (buffer,offset,index) -> (vector<32xf32>)
 %v = vector.extract %values[0] : vector<32xf32> -> f32
 %zero_f = scalar.constant 0.0 : f32
 %nan = scalar.cmpf uno,%v,%v : f32
 %negative = scalar.cmpf olt,%v,%zero_f : f32
 %plus = scalar.constant 1 : i32
 %minus = scalar.constant -1 : i32
 %nan_class = scalar.constant 2 : i32
 %signed = scf.select %negative,%minus,%plus : i32
 %class = scf.select %nan,%nan_class,%signed : i32
 %four = index.constant 4 : index
 %row = index.mul %block,%four : index
 %at = index.add %row,%quarter : index
 %zero = index.constant 0 : offset
 %out = buffer.view %output[%zero] : buffer -> view<16xi32>
 view.store %class,%out[%at] : i32,view<16xi32>
 kernel.return
}
func.def @q1_fixture.init_special(%weight:buffer) {
 %data = global.load @q1_fixture.special_wire : buffer
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<72xi8>
 %dst = buffer.view %weight[%origin] : buffer -> view<72xi8>
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant 72 : index
 scf.for %i = [%zero to %n step %one] {
  %v = view.load %src[%i] : view<72xi8> -> i8
  view.store %v,%dst[%i] : i8,view<72xi8>
 }
 func.return
}
func.def @q1_fixture.expected_special(%weight:buffer,%output:buffer) {
 %data = global.load @q1_fixture.special_expected : buffer
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<16xi32>
 %dst = buffer.view %output[%origin] : buffer -> view<16xi32>
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant 16 : index
 scf.for %i = [%zero to %n step %one] {
  %v = view.load %src[%i] : view<16xi32> -> i32
  view.store %v,%dst[%i] : i32,view<16xi32>
 }
 func.return
}
command.def @q1_fixture.actual_special() launch(%weight:buffer,%output:buffer) {
 kernel.launch @q1_fixture.classify[](%weight,%output) : [](buffer,buffer)
 command.return
}
check.scenario @q1_fixture.special_case {
 check.trial[1](%trial:index,%entropy:check.entropy) {
  %owner = check.generate.fill value(83) : tensor<104xi8>
  %weight = check.tensor.view %owner offset(16) : tensor<104xi8> -> tensor<72xi8>
  check.generate<@q1_fixture.init_special>(%weight) : (tensor<72xi8>) -> ()
  %outowner = check.generate.fill value(-999) : tensor<24xi32>
  %out = check.tensor.view %outowner offset(16) : tensor<24xi32> -> tensor<16xi32>
  check.compare<@q1_fixture.actual_special,@q1_fixture.expected_special>(%weight,%out) : (tensor<72xi8>,tensor<16xi32>) -> () {
   check.expect.bitwise actual(%owner) expected(%owner) : tensor<104xi8>
   check.expect.bitwise actual(%outowner) expected(%outowner) : tensor<24xi32>
  }
 }
 check.return
}
""")

Path(sys.argv[1]).write_text("".join(text))
