#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Two model-shaped full-cut cases; retained checked logical oracle and guards."""

from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: fixture_recipe.py OUTPUT.loom")
text = ["// Synthetic independent correctness anchors; not model performance data.\n"]
text.append("config.def @ggml.linear_q4k_q8_1_x4.token_capacity = 2048 : index\n")
text.append("config.def @ggml.linear_q4k_q8_1_x4.output_capacity = 262144 : index\n")
text.append("config.def @ggml.quantize_q8_1_x4.group_capacity = 524288 : index\n")
text.append(r"""
func.def @projection_test.row_scale(%row: index, %bounded: i1) -> (f32) {
  %one = index.constant 1 : index
  %four = index.constant 4 : index
  %number = scf.if %bounded -> (index) {
    %rem = index.rem %row, %four : index
    scf.yield %rem : index
  } else { scf.yield %row : index }
  %next = index.add %number, %one : index
  %n = index.cast %next : index to i32
  %f = scalar.uitofp %n : i32 to f32
  %value = scf.if %bounded -> (f32) {
    %small = scalar.constant 0.00000762939453125 : f32
    %v = scalar.mulf %f, %small : f32
    scf.yield %v : f32
  } else { scf.yield %f : f32 }
  func.return %value : f32
}
func.def @projection_test.init(%capacity0: index, %width0: index, %columns0: index, %tag0: index, %complex: i1, %active_count0: index, %bounded_rows: i1, %weight_scale: f32, %input: buffer, %weight: buffer, %count: buffer) {
  %capacity = index.assume %capacity0 [range(%capacity0, 1, 128)] : index
  %width = index.assume %width0 [range(%width0, 128, 27648)] : index
  %columns = index.assume %columns0 [range(%columns0, 1, 131072)] : index
  %tag = index.assume %tag0 [range(%tag0, 8, 14)] : index
  %active_count = index.assume %active_count0 [range(%active_count0, 0, 129)] : index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %two = index.constant 2 : index
  %four = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c12 = index.constant 12 : index
  %c13 = index.constant 13 : index
  %c14 = index.constant 14 : index
  %c32 = index.constant 32 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %origin = index.constant 0 : offset
  %half = scalar.constant 0.5 : f32
  %quarter = scalar.constant 0.25 : f16
  %amax = scalar.constant 127.0 : f32
  %unit = scalar.constant 0.0078125 : f32
  %code3 = scalar.constant 3 : i8
  %code33 = scalar.constant 51 : i8
  %codeaa = scalar.constant -86 : i8
  %code1 = scalar.constant 1 : i8
  %code11 = scalar.constant 17 : i8
  %byte0 = scalar.constant 0 : i8
  %raw = buffer.view %input[%origin] : buffer -> view<[%capacity]x[%width]xf32>
  scf.for %r = [%zero to %capacity step %one] {
    %rf = func.call @projection_test.row_scale(%r, %bounded_rows) : (index, i1) -> (f32)
    %uniform = scalar.mulf %rf, %amax : f32
    scf.for %k = [%zero to %width step %one] {
      %value = scf.if %complex -> (f32) {
        %three = index.constant 3 : index
        %modulus = index.constant 251 : index
        %shift = index.mul %r, %three : index
        %number = index.add %k, %shift : index
        %rem = index.rem %number, %modulus : index
        %signed = index.cast %rem : index to i32
        %bias = scalar.constant 125 : i32
        %centered = scalar.subi %signed, %bias : i32
        %f = scalar.sitofp %centered : i32 to f32
        %scaled = scalar.mulf %f, %unit : f32
        %v = scalar.mulf %scaled, %rf : f32
        scf.yield %v : f32
      } else { scf.yield %uniform : f32 }
      view.store %value, %raw[%r, %k] : f32, view<[%capacity]x[%width]xf32>
    }
  }
  %q8 = index.cmp eq, %tag, %c8 : index
  %q5 = index.cmp eq, %tag, %c13 : index
  %q6 = index.cmp eq, %tag, %c14 : index
  %block_width = scf.select %q8, %c32, %c256 : index
  %blocks = index.div %width, %block_width : index
  %b34 = index.constant 34 : index
  %b144 = index.constant 144 : index
  %b176 = index.constant 176 : index
  %b210 = index.constant 210 : index
  %kbytes = scf.select %q5, %b176, %b144 : index
  %kbytes2 = scf.select %q6, %b210, %kbytes : index
  %block_bytes = scf.select %q8, %b34, %kbytes2 : index
  %row_bytes = index.mul %blocks, %block_bytes : index
  %stride = index.cast %block_bytes : index to offset
  %row_stride = index.cast %row_bytes : index to offset
  scf.for %c = [%zero to %columns step %one] {
    %mod4 = index.rem %c, %four : index
    %factor = index.add %mod4, %one : index
    %fi = index.cast %factor : index to i32
    %ff = scalar.uitofp %fi : i32 to f32
    %scale_base = scalar.mulf %ff, %half : f32
    %scale32 = scalar.mulf %scale_base, %weight_scale : f32
    %scale = scalar.fptrunc %scale32 : f32 to f16
    %row_base = index.scale %c, %row_stride : index, offset -> offset
    scf.for %b = [%zero to %blocks step %one] {
      %add = index.scale %b, %stride : index, offset -> offset
      %base = index.add %row_base, %add : offset
      %bytes = buffer.view %weight[%base] : buffer -> view<[%block_bytes]xi8>
      scf.for %j = [%zero to %block_bytes step %one] {
        view.store %byte0, %bytes[%j] : i8, view<[%block_bytes]xi8>
      }
      scf.if %q8 {
        %d = buffer.view %weight[%base] : buffer -> view<1xf16>
        view.store %scale, %d[0] : f16, view<1xf16>
        scf.for %j = [%two to %block_bytes step %one] {
          view.store %code3, %bytes[%j] : i8, view<[%block_bytes]xi8>
        }
      } else {
        scf.if %q6 {
          scf.for %j = [%zero to %c128 step %one] { view.store %code33, %bytes[%j] : i8, view<[%block_bytes]xi8> }
          %b192 = index.constant 192 : index
          %b208 = index.constant 208 : index
          scf.for %j = [%c128 to %b192 step %one] { view.store %codeaa, %bytes[%j] : i8, view<[%block_bytes]xi8> }
          scf.for %j = [%b192 to %b208 step %one] { view.store %code1, %bytes[%j] : i8, view<[%block_bytes]xi8> }
          %dadd = index.constant 208 : offset
          %dorigin = index.add %base, %dadd : offset
          %d = buffer.view %weight[%dorigin] : buffer -> view<1xf16>
          view.store %scale, %d[0] : f16, view<1xf16>
        } else {
          %header = buffer.view %weight[%base] : buffer -> view<2xf16>
          view.store %scale, %header[0] : f16, view<2xf16>
          view.store %quarter, %header[1] : f16, view<2xf16>
          %b16 = index.constant 16 : index
          scf.for %j = [%four to %c12 step %one] { view.store %code1, %bytes[%j] : i8, view<[%block_bytes]xi8> }
          scf.for %j = [%c12 to %b16 step %one] { view.store %code11, %bytes[%j] : i8, view<[%block_bytes]xi8> }
          %b48 = index.constant 48 : index
          %payload = scf.select %q5, %b48, %b16 : index
          scf.for %j = [%payload to %block_bytes step %one] { view.store %code33, %bytes[%j] : i8, view<[%block_bytes]xi8> }
        }
      }
    }
  }
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %padding = scalar.constant 19 : i32
  %n = index.cast %active_count : index to i32
  view.store %padding, %count_view[0] : i32, view<3xi32>
  view.store %padding, %count_view[1] : i32, view<3xi32>
  view.store %n, %count_view[2] : i32, view<3xi32>
  func.return
}
""")
text.append(
    "command.decl @compatible_gated.complete_cut() launch(%count:buffer,%lhs:buffer,%rhs:buffer,%gamma:buffer,%gate:buffer,%up:buffer,%output:buffer)\n"
)
text.append(
    "func.decl @compatible_gated.complete_cut_reference(%count:buffer,%lhs:buffer,%rhs:buffer,%gamma:buffer,%gate:buffer,%up:buffer,%output:buffer)\n"
)
text.append("config.def @loomify.model.hidden_size = 3072 : index\n")
text.append("config.def @loomify.model.rms_epsilon = 0.00001 : f32\n")
for count in (19, 128):
    name = f"compatible_cut_r128_k3072_n8192_active{count}"
    text.append(
        f"check.scenario @{name} {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    )
    text.append(f"    %active = check.literal value({count}) : index\n")
    for key, value in (("rows", 128), ("k", 3072), ("n", 8192), ("q4", 12)):
        text.append(f"    %{key} = check.literal value({value}) : index\n")
    text.append(
        "    %simple = check.literal value(false) : i1\n    %bounded = check.literal value(true) : i1\n    %one = check.literal value(1.0) : f32\n    %two = check.literal value(2.0) : f32\n"
    )
    text.append(
        "    %seed = check.generate.fill value(0.0) : tensor<393216xf32>\n    %count = check.generate.fill value(19) : tensor<3xi32>\n"
    )
    owners = {
        "lhs": (393216, "f32", "0.5", 2),
        "rhs": (393216, "f32", "0.5", 2),
        "gamma": (3072, "f32", "1.0", 2),
        "gate": (14155776, "i8", "-67", 256),
        "up": (14155776, "i8", "-67", 256),
        "output": (1048576, "f32", "0.0", 2),
    }
    for field, (size, typ, value, guard) in owners.items():
        byte = 1 if typ == "i8" else 4
        text.append(
            f"    %{field}_owner = check.generate.fill value({value}) : tensor<{size+2*guard}x{typ}>\n    %{field} = check.tensor.view %{field}_owner offset({byte*guard}) : tensor<{size+2*guard}x{typ}> -> tensor<{size}x{typ}>\n"
        )
    for weight, scale in (("gate", "one"), ("up", "two")):
        text.append(
            f"    check.generate<@projection_test.init>(%rows,%k,%n,%q4,%simple,%active,%bounded,%{scale},%seed,%{weight},%count) : (index,index,index,index,i1,index,i1,f32,tensor<393216xf32>,tensor<14155776xi8>,tensor<3xi32>) -> ()\n"
        )
    for label, offset, size in (("prefix", 0, 2), ("suffix", (1048576 + 2) * 4, 2)):
        text.append(
            f"    %out_{label} = check.tensor.view %output_owner offset({offset}) : tensor<1048580xf32> -> tensor<{size}xf32>\n"
        )
    inactive = (128 - count) * 8192
    if inactive:
        text.append(
            f"    %out_inactive = check.tensor.view %output offset({count*8192*4}) : tensor<1048576xf32> -> tensor<{inactive}xf32>\n"
        )
    names = ["count", *owners]
    types = ["3xi32"] + [f"{size}x{typ}" for size, typ, _, _ in owners.values()]
    text.append(
        "    check.compare<@compatible_gated.complete_cut,@compatible_gated.complete_cut_reference>("
        + ",".join("%" + n for n in names)
        + ") : ("
        + ",".join("tensor<" + t + ">" for t in types)
        + ") -> () {\n"
    )
    text.append(
        "      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>\n"
    )
    for field, (size, typ, _, guard) in owners.items():
        if field == "output":
            text.append(
                f"      check.expect.approximate actual(%{field}_owner) expected(%{field}_owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{size+2*guard}x{typ}>, tensor<{size+2*guard}x{typ}>\n"
            )
        else:
            text.append(
                f"      check.expect.bitwise actual(%{field}_owner) expected(%{field}_owner) : tensor<{size+2*guard}x{typ}>\n"
            )
    for label in ("prefix", "suffix"):
        text.append(
            f"      check.expect.bitwise actual(%out_{label}) expected(%out_{label}) : tensor<2xf32>\n"
        )
    if inactive:
        text.append(
            f"      check.expect.bitwise actual(%out_inactive) expected(%out_inactive) : tensor<{inactive}xf32>\n"
        )
    text.append("    }\n  }\n  check.return\n}\n")
    text.append(f"check.benchmark<@{name}> @{name}.benchmark\n")


Path(sys.argv[1]).write_text("".join(text))
