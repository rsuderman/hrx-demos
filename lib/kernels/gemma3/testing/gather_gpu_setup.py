# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Private synthetic gather owners with exhaustive independent byte checks.

The original CPU fixture stays the bridge/reference source. Check selected rows
before clearing them, then check every remaining word for zero. Both sets of
mismatch counters start poisoned, so missing work cannot pass. A bounded bridge
exports the complete owner, including guards, to the original scalar CPU oracle.
"""

from pathlib import Path
import re
import struct
import sys


def definitions(source, name):
    match = re.search(
        r"^func.def @" + re.escape(name) + r"\([^\n]*\n.*?^}", source, re.M | re.S
    )
    assert match, name
    return match[0]


def row_kernels(gpu, tag, ids, vocabulary):
    """Check sparse rows exactly, clear only those bytes, then scan all words."""
    block = 34 if tag == 8 else 210
    stride = 3840 // (32 if tag == 8 else 256) * block
    size = vocabulary * stride
    patterns = b"".join(
        (
            struct.pack("<e", 1.0) + bytes([i]) * 32
            if tag == 8
            else bytes([17 * i]) * 128
            + bytes(64)
            + bytes([1]) * 16
            + struct.pack("<e", 1.0)
        )
        for i in range(4)
    )
    text = gpu.rodata("gather.fixture.patterns", patterns) + gpu.rodata(
        "gather.fixture.ids", struct.pack("<4i", *ids)
    )
    for clear in [False, True]:
        symbol = "clear_rows" if clear else "check_rows"
        args = "%weight:buffer" if clear else "%weight:buffer,%flags:buffer"
        text += f"""kernel.def @gather.fixture.{symbol}() {{
 %one=index.constant 1:index
 %four=index.constant 4:index
 %threads=index.constant 256:index
 kernel.launch.config workgroups(%four,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch({args}) {{
 %zero=index.constant 0:index
 %origin=index.constant 0:offset
 %step=index.constant 256:index
 %raw_phase=kernel.workgroup.id<x>:index
 %phase=index.assume %raw_phase [range(%raw_phase,0,3)]:index
 %lane=kernel.workitem.id<x>:index
 %rowbytes=index.constant {stride}:index
 %blockbytes=index.constant {block}:index
 %table=global.load @gather.fixture.ids:buffer
 %iv=buffer.view %table[%origin]:buffer -> view<4xi32>
 %id32=view.load %iv[%phase]:view<4xi32> -> i32
 %raw_id=index.cast %id32:i32 to index
 %id=index.assume %raw_id [range(%raw_id,0,{vocabulary-1})]:index
 %base=index.mul %id,%rowbytes:index
 %bytes=buffer.view %weight[%origin]:buffer -> view<{size}xi8>
 %zi=scalar.constant 0:i32
"""
        if clear:
            text += (
                """ %z=scalar.constant 0:i8
 scf.for %j=[%lane to %rowbytes step %step] {
  %at=index.add %base,%j:index
"""
                + f"""  %bounded=index.assume %at [range(%at,0,{size-1})]:index
  view.store %z,%bytes[%bounded]:i8,view<{size}xi8>
 }}
"""
            )
        else:
            text += (
                f""" %bank=global.load @gather.fixture.patterns:buffer
 %patterns=buffer.view %bank[%origin]:buffer -> view<{len(patterns)}xi8>
 %bankbase=index.mul %phase,%blockbytes:index
 %sum=scf.for %j=[%lane to %rowbytes step %step](%acc=%zi:i32) -> (i32) {{
"""
                + gpu.indent(gpu.udiv("within", "j", "blockbytes", "rem"), 2)
                + f"""  %want_at=index.add %bankbase,%within:index
  %bounded_want=index.assume %want_at [range(%want_at,0,{len(patterns)-1})]:index
  %want=view.load %patterns[%bounded_want]:view<{len(patterns)}xi8> -> i8
  %at=index.add %base,%j:index
  %bounded=index.assume %at [range(%at,0,{size-1})]:index
  %got=view.load %bytes[%bounded]:view<{size}xi8> -> i8
  %bad=scalar.cmpi ne,%got,%want:i8
  %bad32=scalar.extui %bad:i1 to i32
  %next=scalar.addi %acc,%bad32:i32
  scf.yield %next:i32
 }}
 %total=kernel.workgroup.reduce<addi> %sum:i32
 %leader=index.cmp eq,%lane,%zero:index
 scf.if %leader {{
  %fv=buffer.view %flags[%origin]:buffer -> view<4xi32>
  view.store %total,%fv[%phase]:i32,view<4xi32>
 }}
"""
            )
        text += " kernel.return\n}\n"
    text += (
        """kernel.def @gather.fixture.check_zero(%words:index) {
"""
        + gpu.config(16384, max_size=268435456).replace("%size", "%words")
        + """} launch(%words:index,%weight:buffer,%flags:buffer) {
 %zero=index.constant 0:index
 %one=index.constant 1:index
 %sixtyfour=index.constant 64:index
 %step=index.constant 256:index
 %chunk=index.constant 16384:index
 %group=kernel.workgroup.id<x>:index
 %lane=kernel.workitem.id<x>:index
 %base=index.mul %group,%chunk:index
 %first=index.add %base,%lane:index
 %origin=index.constant 0:offset
 %zi=scalar.constant 0:i32
 %v=buffer.view %weight[%origin]:buffer -> view<[%words]xi32>
 %sum=scf.for %j=[%zero to %sixtyfour step %one](%acc=%zi:i32) -> (i32) {
  %delta=index.mul %j,%step:index
  %i=index.add %first,%delta:index
  %valid=index.cmp ult,%i,%words:index
  %bad=scf.if %valid -> (i32) {
   %word=view.load %v[%i]:view<[%words]xi32> -> i32
   %different=scalar.cmpi ne,%word,%zi:i32
   %bit=scalar.extui %different:i1 to i32
   scf.yield %bit:i32
  } else { scf.yield %zi:i32 }
  %next=scalar.addi %acc,%bad:i32
  scf.yield %next:i32
 }
 %total=kernel.workgroup.reduce<addi> %sum:i32
 %leader=index.cmp eq,%lane,%zero:index
 scf.if %leader {
  %extra=index.constant 16383:index
  %round=index.add %words,%extra:index
  %chunks=index.div %round,%chunk:index
  %fv=buffer.view %flags[%origin]:buffer -> view<[%chunks]xi32>
  %valid_group=index.cmp ult,%group,%chunks:index
  scf.if %valid_group {
   view.store %total,%fv[%group]:i32,view<[%chunks]xi32>
  }
 }
 kernel.return
}
"""
    )
    return text


def owner_fill(gpu, size, destination, prefix, value=0):
    """Split large owners into typed views within the existing fill bound."""
    assert size % 4 == 0
    words = size // 4
    split = min(words, 134217728)
    text = f" %{prefix}_bits=scalar.constant {value}:i32\n"
    for i, (start, length) in enumerate([(0, split), (split, words - split)]):
        if not length:
            continue
        name = f"{prefix}_{i}"
        text += f""" %{name}_origin=index.constant {start*4}:offset
 %{name}_view=buffer.view %{destination}[%{name}_origin]:buffer -> view<{length}xi32>
 %{name}_words=index.constant {length}:index
 kernel.launch @fixture.private_setup.fill[%{name}_words](%{name}_words,%{prefix}_bits,%{name}_view):[index](index,i32,view<{length}xi32>)
"""
    return text


def build(gpu, source, tag, bridge=False):
    assert tag in [8, 14]
    stride = 4080 if tag == 8 else 3150
    vocabulary = 32 if bridge else 262208
    ids = [0, 15, 16, 31] if bridge else [0, 262143, 262144, 262207]
    size = vocabulary * stride
    words = size // 4
    chunks = (words + 16383) // 16384
    flags = chunks + 4
    original_size = 262208 * stride
    init = definitions(source, "gemma3.gather.init")
    assert re.search(
        r"%row_stride\s*=\s*index.constant " + str(stride) + r"\s*:\s*offset", init
    )
    for i, physical in enumerate([0, 262143, 262144, 262207]):
        assert re.search(
            r"%id"
            + str(i)
            + r"\s*=\s*scalar.constant "
            + str(physical)
            + r"\s*:\s*i32",
            init,
        )
    expected = definitions(source, "gemma3.gather.expected")
    assert not re.search(r"%weight\b", expected.split("{", 1)[1])
    if bridge:
        for old, new in zip([0, 262143, 262144, 262207], ids):
            if old:
                init = init.replace(
                    f"scalar.constant {old} : i32", f"scalar.constant {new} : i32"
                )
    control = (
        init.split("  scf.for %r =", 1)[0].replace(
            "@gemma3.gather.init", "@gemma3.gather.control_init", 1
        )
        + "  func.return\n}\n"
    )
    assert not re.search(r"%weight\b", control.split("{", 1)[1])
    text = (
        source.replace(definitions(source, "gemma3.gather.init"), init)
        + control
        + gpu.owner_kernels()
        + row_kernels(gpu, tag, ids, vocabulary)
    )
    text += """kernel.def @gather.fixture.initialize() {
 %one=index.constant 1:index
 kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%weight:buffer,%ids:buffer,%epoch:buffer,%count:buffer) {
 func.call @gemma3.gather.init(%weight,%ids,%epoch,%count):(buffer,buffer,buffer,buffer) -> ()
 kernel.return
}
"""
    if bridge:
        # A bounded CPU scalar versus GPU constructor bridge. The gather itself
        # still runs at original full physical IDs in the main qualification.
        case = "gather.fixture.bridge"
        scenario = f"""check.scenario @{case} {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %owner=check.generate.fill value(-67):tensor<{size+32}xi8>
  %weight=check.tensor.view %owner offset(16):tensor<{size+32}xi8> -> tensor<{size}xi8>
  %ids=check.generate.fill value(-17):tensor<8xi32>
  %epoch=check.generate.fill value(-17):tensor<8xi32>
  %count=check.generate.fill value(-17):tensor<3xi32>
  %flags=check.generate.fill value(-991):tensor<{flags}xi32>
  check.compare<@gather.fixture.bridge_actual,@gather.fixture.bridge_expected>(%owner,%weight,%ids,%epoch,%count,%flags):(tensor<{size+32}xi8>,tensor<{size}xi8>,tensor<8xi32>,tensor<8xi32>,tensor<3xi32>,tensor<{flags}xi32>) -> () {{
   check.expect.bitwise actual(%owner) expected(%owner):tensor<{size+32}xi8>
   check.expect.bitwise actual(%ids) expected(%ids):tensor<8xi32>
   check.expect.bitwise actual(%epoch) expected(%epoch):tensor<8xi32>
   check.expect.bitwise actual(%count) expected(%count):tensor<3xi32>
   check.expect.bitwise actual(%flags) expected(%flags):tensor<{flags}xi32>
  }}
 }}
 check.return
}}
"""
        text = re.sub(
            r"^check.scenario @\S+\s*{.*?^}",
            lambda m: scenario,
            text,
            flags=re.M | re.S,
        )
        actual_name = "gather.fixture.bridge_actual"
        expected_name = "gather.fixture.bridge_expected"
        args = "%owner:buffer,%weight:buffer,%ids:buffer,%epoch:buffer,%count:buffer,%flags:buffer"
        root_size = size + 32
        offset = 16
    else:
        old = f"tensor<{original_size}xi8>"
        assert text.count(old) == 4, text.count(old)
        text = text.replace(old, f"tensor<{flags}xi32>")
        text = re.sub(
            r"(%weight\s*=\s*check.generate.fill value\()0(\)\s*:\s*tensor<"
            + str(flags)
            + r"xi32>)",
            r"\g<1>-991\2",
            text,
        )
        text = re.sub(r"    check.generate<@gemma3.gather.init>[^\n]*\n", "", text)
        old_compare = re.search(
            r"check.compare<@gemma3.gather.actual, @gemma3.gather.expected>[^\n]*", text
        )[0]
        new_compare = (
            old_compare.replace(
                "@gemma3.gather.actual, @gemma3.gather.expected",
                "@gather.fixture.actual, @gather.fixture.expected",
            )
            .replace("%count, %output)", "%count, %output, %storage)")
            .replace("tensor<8x3840xf32>)", "tensor<8x3840xf32>, tensor<30728xf32>)")
        )
        text = text.replace(old_compare, new_compare)
        # Failures cannot hide behind a CPU copy of the intended initializer.
        text = re.sub(
            r"(check.generate.fill value\()(-77|0)(\) : tensor<(?:8|3)xi32>)",
            r"\g<1>-17\3",
            text,
        )
        text = text.replace(
            "check.generate.fill value(123.5)", "check.generate.fill value(-17.0)"
        )
        actual_name = "gather.fixture.actual"
        expected_name = "gather.fixture.expected"
        args = "%weight:buffer,%ids:buffer,%epoch:buffer,%count:buffer,%output:buffer,%storage:buffer"
        root_size = size
        offset = 0
    text += f"command.def @{actual_name}() launch({args}) {{\n"
    text += f" %bytes=index.constant {root_size}:offset\n %root=buffer.alloca<global> align(256) %bytes:buffer\n"
    text += owner_fill(gpu, root_size, "root", "rootfill")
    text += f" %origin=index.constant {offset}:offset\n %payload=buffer.view %root[%origin]:buffer -> view<{size}xi8>\n"
    for role, count, value in [("ids", 8, -77), ("epoch", 8, 0), ("count", 3, 0)]:
        text += owner_fill(gpu, count * 4, role, "setup_" + role, value)
    if not bridge:
        text += owner_fill(
            gpu,
            30728 * 4,
            "storage",
            "setup_output",
            struct.unpack("<i", struct.pack("<f", 123.5))[0],
        )
    text += f" kernel.launch @gather.fixture.initialize[](%payload,%ids,%epoch,%count):[](view<{size}xi8>,buffer,buffer,buffer)\n"
    if bridge:
        text += f" %export_words=index.constant {root_size//4}:index\n kernel.launch @fixture.private_setup.copy[%export_words](%export_words,%root,%owner):[index](index,buffer,buffer)\n"
        flag_operand = "%flags"
    else:
        text += f" command.launch @gemma3.gather.actual(%payload,%ids,%epoch,%count,%output):(view<{size}xi8>,buffer,buffer,buffer,buffer)\n"
        flag_operand = "%weight"
    text += f""" kernel.launch @gather.fixture.check_rows[](%payload,{flag_operand}):[](view<{size}xi8>,buffer)
 kernel.launch @gather.fixture.clear_rows[](%payload):[](view<{size}xi8>)
 %words=index.constant {words}:index
 %flag_offset=index.constant 16:offset
 %tail_flags=buffer.view {flag_operand}[%flag_offset]:buffer -> view<{chunks}xi32>
 kernel.launch @gather.fixture.check_zero[%words](%words,%payload,%tail_flags):[index](index,view<{size}xi8>,view<{chunks}xi32>)
 command.return
}}
func.def @{expected_name}({args}) {{
 %origin=index.constant 0:offset
"""
    if bridge:
        text += f" %owner_bytes=index.constant {root_size}:offset\n %byte_zero=scalar.constant 0:i8\n buffer.fill %byte_zero,%owner[%origin],%owner_bytes:i8\n"
    for role, count, value in [("ids", 8, -77), ("epoch", 8, 0), ("count", 3, 0)]:
        text += f" %{role}_bytes=index.constant {count*4}:offset\n %{role}_value=scalar.constant {value}:i32\n buffer.fill %{role}_value,%{role}[%origin],%{role}_bytes:i32\n"
    if bridge:
        text += " func.call @gemma3.gather.init(%weight,%ids,%epoch,%count):(buffer,buffer,buffer,buffer) -> ()\n"
    else:
        text += " %output_bytes=index.constant 122912:offset\n %output_value=scalar.constant 123.5:f32\n buffer.fill %output_value,%storage[%origin],%output_bytes:f32\n func.call @gemma3.gather.control_init(%weight,%ids,%epoch,%count):(buffer,buffer,buffer,buffer) -> ()\n func.call @gemma3.gather.expected(%weight,%ids,%epoch,%count,%output):(buffer,buffer,buffer,buffer,buffer) -> ()\n"
    flag_operand = "%flags" if bridge else "%weight"
    text += f" %flag_bytes=index.constant {flags*4}:offset\n %zero=scalar.constant 0:i32\n buffer.fill %zero,{flag_operand}[%origin],%flag_bytes:i32\n func.return\n}}\n"
    return text


if __name__ == "__main__":
    helper, checks, tag, out = sys.argv[1:5]
    sys.path.insert(0, str(Path(helper).parent))
    import private_setup

    Path(out).write_text(
        build(
            private_setup,
            Path(checks).read_text(),
            int(tag),
            "--bridge" in sys.argv[5:],
        )
    )
