# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""GPU setup for prepared-attention correctness fixtures, never timed subjects."""

import importlib.util
import math
from pathlib import Path
import re
import struct

_spec = importlib.util.spec_from_file_location(
    "attention_fixture_gpu_setup",
    Path(__file__).parents[2] / "attention/testing/split_context/gpu_setup.py",
)
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


def query_recipe(initializer):
    match = re.search(
        r"      scf.for %lane = [^\n]+\n(.*?)      view.store (%\w+),\s*%q\[",
        initializer,
        re.S,
    )
    assert match, "prepared-query recipe changed"
    body = match[1]
    assert "@" not in body and "view." not in body
    body = re.sub(
        r"%g6_six = index.constant \d+ : index",
        "%g6_six = index.add %gqa,%zero : index",
        body,
    )
    return body, match[2]


def small_kernel(symbol, h, recipe, max_size):
    body, value = recipe
    params = "%size:index,%qs:index,%ms:index,%os:index,%fs:index,%qh:index,%gqa:index,%validrows:index,%count:i32,%position:i32,%pages:index,%blocks:index"
    buffers = (
        "%eowner:buffer,%mowner:buffer,%qowner:buffer,%owner:buffer,%flag_owner:buffer"
    )
    text = f"kernel.def @{symbol}(%size:index) {{\n{g.config(256, max_size)}}} launch({params},{buffers}) {{\n"
    text += """  %group = kernel.workgroup.id<x> : index
  %lane_id = kernel.workitem.id<x> : index
  %threads = index.constant 256 : index
  %base = index.mul %group,%threads : index
  %i = index.add %base,%lane_id : index
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %negative = scalar.constant -77 : i32
  %zi = scalar.constant 0 : i32
  %nan = scalar.constant 2143289344 : i32
  %out_poison = scalar.constant -991.0 : f32
"""
    epoch = """%four = index.constant 4 : index
%five_e = index.constant 5 : index
%nine = index.constant 9 : index
%ge = index.cmp uge,%i,%four : index
%lt = index.cmp ult,%i,%nine : index
%inside = scalar.andi %ge,%lt : i1
%is_count = index.cmp eq,%i,%four : index
%is_position = index.cmp eq,%i,%five_e : index
%packet0 = scf.select %is_position,%position,%zi : i32
%packet = scf.select %is_count,%count,%packet0 : i32
%value = scf.select %inside,%packet,%negative : i32
"""
    mapping = """%start = index.constant 513 : index
%end = index.add %start,%pages : index
%ge = index.cmp uge,%i,%start : index
%lt = index.cmp ult,%i,%end : index
%inside = scalar.andi %ge,%lt : i1
%value = scf.if %inside -> (i32) {
  %page = index.sub %i,%start : index
  %page32 = index.cast %page : index to i32
  %blocks32 = index.cast %blocks : index to i32
  %five = scalar.constant 5 : i32
  %seven = scalar.constant 7 : i32
  %a = scalar.muli %page32,%five : i32
  %b = scalar.addi %a,%seven : i32
  %p = scalar.remui %b,%blocks32 : i32
  scf.yield %p : i32
} else { scf.yield %negative : i32 }
"""
    # The payload range is fixed even for no-work trials. Compute the finite
    # recipe, then select exact NaN bits for inactive rows; zero-width query
    # ranges trigger pathological branch-fact work under the pinned compiler.
    query = """%end = index.sub %qs,%one : index
%ge = index.cmp uge,%i,%one : index
%lt = index.cmp ult,%i,%end : index
%inside = scalar.andi %ge,%lt : i1
%value = scf.if %inside -> (i32) {
  %flat = index.sub %i,%one : index
"""
    query += f"  %H = index.constant {h} : index\n  %QH = index.assume %qh [range(%qh, 1, 512)] : index\n  %Q = index.mul %QH,%H : index\n"
    query += g.indent(g.udiv("r", "flat", "Q"), 2)
    query += g.indent(g.udiv("column_q", "flat", "Q", "rem"), 2)
    query += g.indent(g.udiv("h", "column_q", "H"), 2)
    query += g.indent(g.udiv("lane", "column_q", "H", "rem"), 2)
    query += """  %five = index.constant 5 : index
""" + g.indent(g.udiv("rp", "r", "five", "rem"), 2)
    query += """  %ri = index.cast %rp : index to i32
  %h1 = index.add %h,%one : index
  %hi = index.cast %h1 : index to i32
  %hb = index.mul %h,%H : index
  %seven_i = scalar.constant 7 : i32
  %s64 = scalar.constant 0.015625 : f32
  %zf = scalar.constant 0.0 : f32
"""
    query += g.indent(body, 2)
    query += f"  %computed = scalar.bitcast {value} : f32 to i32\n"
    query += """  %live = index.cmp ult,%r,%validrows : index
  %chosen = scf.select %live,%computed,%nan : i32
  scf.yield %chosen : i32
} else { scf.yield %nan : i32 }
"""
    roles = [
        ("eowner", "12", epoch),
        ("mowner", "%ms", mapping),
        ("qowner", "%qs", query),
        ("owner", "%os", "%value = scalar.bitcast %out_poison : f32 to i32\n"),
        ("flag_owner", "%fs", "%value = scalar.constant -77 : i32\n"),
    ]
    for role, size, code in roles:
        if size == "12":
            text += "  %epoch_words = index.constant 12 : index\n"
            bound, shape = "%epoch_words", "12"
        else:
            bound, shape = size, "[" + size + "]"
        text += f"  %{role}_valid = index.cmp ult,%i,{bound} : index\n  scf.if %{role}_valid {{\n"
        text += g.indent(code, 4)
        text += f"    %view = buffer.view %{role}[%origin] : buffer -> view<{shape}xi32>\n    view.store %value,%view[%i] : i32,view<{shape}xi32>\n  }}\n"
    return text + "  kernel.return\n}\n"


def migrate(text, cases, key, value, bridge=False):
    definitions = {}
    for match in re.finditer(
        r"^(func.def|command.def|check.scenario) @([^\s(]+)[^\n]*\n.*?^\}",
        text,
        re.M | re.S,
    ):
        identity = match[1], match[2]
        assert identity not in definitions, identity
        definitions[identity] = match[0]
    max_tokens = max(g.MAX_TOKENS, *(c["P"] or c["C"] for c in cases))
    max_size = max(c["cachehalves"] for c in cases)
    max_small = max(
        max(
            12,
            c["maps"] + 2,
            c["query_words"] + 2,
            c["outsize"] + 2,
            (c["cachehalves"] + 4095) // 4096 + 2,
        )
        for c in cases
    )
    assert max_tokens <= 262144 and max_size < 2**31 and max_small < 2**31
    extra = [g.copy_kernel(max_size=max_size)] if bridge else []
    pages = [-1] * (129 * 128)
    for blocks in range(1, 129):
        if math.gcd(5, blocks) == 1:
            for logical in range(blocks):
                pages[blocks * 128 + (5 * logical + 7) % blocks] = logical
    extra.append(g.rodata("fixture.context_gpu.pages", struct.pack("<16512i", *pages)))
    kernels, small, bridge_patterns, rewrites = set(), {}, set(), {}
    for case in cases:
        n, kh, h = case["name"], case["kh"], case["H"]
        style = case["style"]
        physical = case["P"] or case["C"]
        assert h in (64, 128)
        assert (
            0 <= case["length"] <= physical
        ), "wrapped initialization needs a new recipe"
        assert case["cachehalves"] == 642 + 4 * physical * kh * h + 8
        assert 0 < case["qh"] <= 512 and 0 < case["gqa"] <= 16
        assert not case["P"] or (case["P"] % 64 == 0 and case["P"] // 64 <= 128)
        assert not case["P"] or math.gcd(5, case["P"] // 64) == 1
        chunks = (case["cachehalves"] + 4095) // 4096
        geometry = kh, h, style
        symbol = g.cache_symbol(kh, h, style=style)
        if geometry not in kernels:
            kernels.add(geometry)
            bank = f"fixture.context_gpu.k{kh}h{h}" + (
                "_cancel" if style == "cancel" else ""
            )
            for role, period, func in [("keys", 17, key), ("values", 13, value)]:
                if style == "cancel":
                    period = 2
                    func = (
                        (lambda t, head, d: 32768.0 if t == 0 and d <= 1 else 0.0)
                        if role == "keys"
                        else (
                            lambda t, head, d: (1.0 if t == 0 else 0.0) + (d % 7) / 32
                        )
                    )
                extra.append(
                    g.rodata(
                        bank + "." + role,
                        b"".join(
                            struct.pack("<e", func(t, head, d))
                            for t in range(period)
                            for head in range(kh)
                            for d in range(h)
                        ),
                    )
                )
            extra.append(
                g.cache_kernels(
                    kh, h, style=style, max_tokens=max_tokens, max_size=max_size
                )
            )
        init = definitions["func.def", n + ".init"]
        metadata = init.replace("@" + n + ".init", "@" + n + ".gpu_metadata", 1)
        metadata = re.sub(r",\s*%cache:\s*buffer", "", metadata, count=1)
        metadata, count = re.subn(
            r"  %end = [^\n]+\n  scf.for %logical = .*?\n  }\n",
            "",
            metadata,
            flags=re.S,
        )
        assert count == 1 and "%cache" not in metadata
        extra.append(metadata)
        recipe = query_recipe(init)
        recipe_key = h, recipe
        if recipe_key not in small:
            small[recipe_key] = f"fixture.prefill_gpu.small_{len(small)}"
            extra.append(small_kernel(small[recipe_key], h, recipe, max_small))
        small_symbol = small[recipe_key]
        pattern = (
            h,
            style,
            case["state"],
            bool(case["P"]),
            not case["validrows"],
            case["C"] > 8192,
            recipe,
        )
        take_bridge = pattern not in bridge_patterns
        bridge_patterns.add(pattern)
        bridge_arm = "selected" if "selected" in case["arms"] else case["arms"][0]
        for arm in case["arms"]:
            if bridge and (not take_bridge or arm != bridge_arm):
                continue
            scenario = definitions["check.scenario", n + "." + arm + ".case"]
            command = definitions["command.def", n + "." + arm + ".actual"]
            expected_name = re.search(r"check.compare<@[^,]+,\s*@([^>]+)>", scenario)[1]
            expected = definitions["func.def", expected_name]
            shapes = [
                ("eowner", 12, "i32", "-77"),
                ("mowner", case["maps"] + 2, "i32", "-77"),
                ("qowner", case["query_words"] + 2, "f32", "nan"),
                ("owner", case["outsize"] + 2, "f32", "-991.0"),
                ("flag_owner", chunks + 2, "i32", "-77"),
            ]
            for role, size, typ, fill in shapes[:-1]:
                assert (
                    f"%{role} = check.generate.fill value({fill}) : tensor<{size}x{typ}>"
                    in scenario
                )
            assert (
                f"%cache = check.generate.fill value(nan) : tensor<{case['cachehalves']}xf16>"
                in scenario
            )
            old_params = command.split("launch(", 1)[1].split(") {", 1)[0]
            assert re.findall(r"%(\w+)\s*:", old_params) == [
                "epoch",
                "map",
                "q",
                "cache",
                "out",
            ]
            params = (
                old_params
                if bridge
                else re.sub(r",\s*%cache:\s*buffer", "", old_params)
            )
            if bridge:
                params = re.sub(r"%cache:\s*buffer", "%setup_export:buffer", params)
            owner_params = ",".join("%" + role + ":buffer" for role, *_ in shapes)
            owners = ",".join("%" + role for role, *_ in shapes)
            owner_types = ",".join(
                f"tensor<{size}x{typ}>" for _, size, typ, _ in shapes
            )
            suffix = (
                ",%setup_flags:buffer,"
                + owner_params
                + (",%setup_reference:buffer" if bridge else "")
            )
            wrapper = f"command.def @{n}.gpu_{arm}() launch({params}{suffix}) {{\n"
            fields = dict(
                size=case["cachehalves"],
                physical=physical,
                pool=case["P"],
                blocks=max(1, case["P"] // 64),
                inverse=pow(5, -1, case["P"] // 64) if case["P"] else 0,
                length=case["length"],
                append1=64 if case["state"] else max_tokens,
                append2=max_tokens,
            )
            fields.update(
                qs=case["query_words"] + 2,
                ms=case["maps"] + 2,
                os=case["outsize"] + 2,
                fs=chunks + 2,
                qh=case["qh"],
                gqa=case["gqa"],
                validrows=case["validrows"],
                pages=case["pages"],
            )
            fields["small_size"] = max(
                12, fields["qs"], fields["ms"], fields["os"], fields["fs"]
            )
            wrapper += "".join(
                f"  %setup_{k} = index.constant {v} : index\n"
                for k, v in fields.items()
            )
            wrapper += f"  %setup_count = scalar.constant {case['active']} : i32\n  %setup_position = scalar.constant {case['base']} : i32\n"
            wrapper += f"  %setup_bytes = index.constant {case['cachehalves']*2} : offset\n  %cache = buffer.alloca<global> align(256) %setup_bytes : buffer\n"
            small_args = ",".join(
                "%setup_" + x
                for x in [
                    "small_size",
                    "qs",
                    "ms",
                    "os",
                    "fs",
                    "qh",
                    "gqa",
                    "validrows",
                    "count",
                    "position",
                    "pages",
                    "blocks",
                ]
            )
            wrapper += f"  kernel.launch @{small_symbol}[%setup_small_size]({small_args},{owners}) : [index](index,index,index,index,index,index,index,index,i32,i32,index,index,buffer,buffer,buffer,buffer,buffer)\n"
            cache_args = ",".join(
                "%setup_" + x
                for x in ["size", "physical", "pool", "blocks", "inverse", "length"]
            )
            wrapper += f"  kernel.launch @{symbol}.initialize[%setup_size]({cache_args},%cache) : [index](index,index,index,index,index,index,buffer)\n"
            wrapper += f"  command.launch @{n}.{arm}.actual(%epoch,%map,%q,%cache,%out) : (buffer,buffer,buffer,buffer,buffer)\n"
            wrapper += f"  kernel.launch @{symbol}.verify[%setup_size]({cache_args},%setup_append1,%setup_append2,%cache,%setup_flags) : [index](index,index,index,index,index,index,index,index,buffer,buffer)\n"
            if bridge:
                wrapper += "  kernel.launch @fixture.context_gpu.copy[%setup_size](%setup_size,%cache,%setup_export) : [index](index,buffer,buffer)\n"
            wrapper += "  command.return\n}\n"
            expected = expected.replace(
                "@" + expected_name + "(", f"@{n}.gpu_expected_{arm}(", 1
            )
            expected_args = re.findall(r"%(\w+)\s*:", expected.split(") {", 1)[0])
            assert expected_args[:3] == ["epoch", "map", "q"], expected_args
            if not bridge:
                expected = re.sub(r",\s*%cache:\s*buffer", "", expected, count=1)
                expected = re.sub(
                    r"func.call @"
                    + re.escape(n)
                    + r"\.step\((%\w+),%\w+,%epoch,%cache\) : \(index,i32,buffer,buffer\)",
                    "func.call @" + n + r".epoch(\1,%epoch) : (index,buffer)",
                    expected,
                )
                assert "%cache" not in expected
            expected = expected.replace(") {", suffix + ") {", 1)
            oracle = "  %setup_origin = index.constant 0 : offset\n"
            if bridge:
                oracle += f"  %setup_cache_bytes = index.constant {case['cachehalves']*2} : offset\n  buffer.copy %setup_reference[%setup_origin],%cache[%setup_origin],%setup_cache_bytes\n"
            else:
                for role, size, typ, fill in shapes:
                    oracle += f"  %setup_{role}_bytes = index.constant {size*4} : offset\n  %setup_{role}_fill = scalar.constant {fill} : {typ}\n  buffer.fill %setup_{role}_fill,%{role}[%setup_origin],%setup_{role}_bytes : {typ}\n"
                oracle += f"  func.call @{n}.gpu_metadata(%epoch,%map,%q) : (buffer,buffer,buffer)\n"
            oracle += f"  %setup_flag_bytes = index.constant {chunks*4} : offset\n  %setup_zero = scalar.constant 0 : i32\n  buffer.fill %setup_zero,%setup_flags[%setup_origin],%setup_flag_bytes : i32\n"
            expected = expected.replace(") {", ") {\n" + oracle, 1)
            case_text = scenario
            if bridge:
                compare = next(
                    x for x in case_text.splitlines() if "check.compare<" in x
                )
                case_text = case_text.replace(
                    compare,
                    f"    %setup_export = check.generate.fill value(-123.0) : tensor<{case['cachehalves']}xf16>\n"
                    + compare,
                )
            else:
                case_text = re.sub(
                    r"    %cache = check.generate.fill[^\n]+\n", "", case_text
                )
                case_text = re.sub(
                    r"    check.generate<@" + re.escape(n) + r"\.init>[^\n]+\n",
                    "",
                    case_text,
                )
                case_text = re.sub(r",\s*%cache", "", case_text)
                case_text = re.sub(
                    r",\s*tensor<" + str(case["cachehalves"]) + r"xf16>", "", case_text
                )
                case_text = re.sub(
                    r"check.generate.fill value\([^)]*\)( : tensor<\d+xi32>)",
                    r"check.generate.fill value(-1234567)\1",
                    case_text,
                )
                case_text = re.sub(
                    r"check.generate.fill value\([^)]*\)( : tensor<\d+xf32>)",
                    r"check.generate.fill value(-1234567.0)\1",
                    case_text,
                )
            flags = f"    %flag_owner = check.generate.fill value({'-77' if bridge else '-1234567'}) : tensor<{chunks+2}xi32>\n    %setup_flags = check.tensor.view %flag_owner offset(4) : tensor<{chunks+2}xi32> -> tensor<{chunks}xi32>\n    %flag_prefix = check.tensor.view %flag_owner offset(0) : tensor<{chunks+2}xi32> -> tensor<1xi32>\n    %flag_suffix = check.tensor.view %flag_owner offset({(chunks+1)*4}) : tensor<{chunks+2}xi32> -> tensor<1xi32>\n"
            compare = next(x for x in case_text.splitlines() if "check.compare<" in x)
            changed = re.sub(
                r"check.compare<@[^,]+,\s*@[^>]+>",
                f"check.compare<@{n}.gpu_{arm},@{n}.gpu_expected_{arm}>",
                compare,
            )
            if bridge:
                changed = re.sub(r",\s*%cache", ",%setup_export", changed, count=1)
            changed = changed.replace(
                ") : (", ",%setup_flags," + owners + ") : (", 1
            ).replace(
                ") -> () {", f",tensor<{chunks}xi32>," + owner_types + ") -> () {", 1
            )
            if bridge:
                changed = changed.replace(") : (", ",%cache) : (", 1).replace(
                    ") -> () {", f",tensor<{case['cachehalves']}xf16>) -> () {{", 1
                )
            case_text = case_text.replace(compare, flags + changed)
            flag_check = f"      check.expect.bitwise actual(%setup_flags) expected(%setup_flags) : tensor<{chunks}xi32>\n"
            if bridge:
                case_text = case_text.replace(
                    "actual(%cache) expected(%cache)",
                    "actual(%setup_export) expected(%setup_export)",
                )
                case_text = case_text.replace(
                    "    }\n  }\n  check.return",
                    flag_check + "    }\n  }\n  check.return",
                )
            else:
                case_text = re.sub(
                    r"      check.expect.bitwise actual\(%cache\)[^\n]+\n",
                    flag_check,
                    case_text,
                )
            guards = "      check.expect.bitwise actual(%flag_prefix) expected(%flag_prefix) : tensor<1xi32>\n      check.expect.bitwise actual(%flag_suffix) expected(%flag_suffix) : tensor<1xi32>\n"
            case_text = case_text.replace(
                "    }\n  }\n  check.return", guards + "    }\n  }\n  check.return"
            )
            rewrites[scenario] = case_text
            extra.extend([wrapper, expected])
    text = re.sub(
        r"^check.scenario @[^\n]+\n.*?^\}",
        lambda m: rewrites.get(m[0], "" if bridge else m[0]),
        text,
        flags=re.M | re.S,
    )
    text = re.sub(r"^check.benchmark[^\n]*\n", "", text, flags=re.M)
    return text + "\n" + "\n".join(extra)


def derive_cases(text):
    """Decode only the guarded schema owned by h128_wave32_fixtures.py."""
    definitions = {}
    for match in re.finditer(
        r"^(func.def|command.def|check.scenario) @([^\s(]+)[^\n]*\n.*?^\}",
        text,
        re.M | re.S,
    ):
        definitions[match[1], match[2]] = match[0]
    cases = {}

    def index_value(code, name):
        found = re.search(r"%" + name + r" = index.constant (-?\d+) : index", code)
        assert found, name
        return int(found[1])

    def owner_words(code, name, typ):
        found = re.search(
            r"%"
            + name
            + r" = check.generate.fill value\([^)]*\) : tensor<(\d+)x"
            + typ
            + r">",
            code,
        )
        assert found, name
        return int(found[1])

    for kind, record in definitions:
        if kind != "check.scenario":
            continue
        found = re.fullmatch(r"(wave32_[^.]+)\.([^.]+)\.case", record)
        assert found, record
        name, arm = found.groups()
        if name in cases:
            cases[name]["arms"].append(arm)
            continue
        init = definitions["func.def", name + ".init"]
        command = definitions["command.def", name + "." + arm + ".actual"]
        epoch = definitions["func.def", name + ".epoch"]
        scenario = definitions[kind, record]
        row = {key: index_value(command, key) for key in ["R", "C", "P", "QH", "KH"]}
        h = index_value(init, "H")
        active = int(re.search(r"%active = scalar.constant (-?\d+) : i32", epoch)[1])
        base = index_value(init, "b")
        negative = re.search(r"%neg = scalar.constant (-?\d+) : i32", init)
        if negative:
            base = int(negative[1])
        assert row["QH"] % row["KH"] == 0
        case = dict(
            name=name,
            R=row["R"],
            C=row["C"],
            P=row["P"],
            H=h,
            kh=row["KH"],
            qh=row["QH"],
            gqa=row["QH"] // row["KH"],
            active=active,
            base=base,
            validrows=index_value(init, "validrows"),
            length=index_value(init, "end"),
            pages=index_value(init, "pages") if row["P"] else 0,
            maps=owner_words(scenario, "mowner", "i32") - 2,
            query_words=owner_words(scenario, "qowner", "f32") - 2,
            outsize=owner_words(scenario, "owner", "f32") - 2,
            cachehalves=owner_words(scenario, "cache", "f16"),
            state=("func.def", name + ".step") in definitions,
            style=(
                "cancel"
                if "%cancel_key =" in definitions["func.def", name + ".fill_token"]
                else "plain"
            ),
            arms=[arm],
        )
        if case["state"]:
            assert index_value(command, "b1") == 64 and index_value(command, "b2") == 0
            assert re.search(r"%append1 = scalar.constant 1 : i32", command)
            assert re.search(r"%append2 = scalar.constant 0 : i32", command)
            assert command.count("kernel.launch @" + name + ".advance(") == 2
        assert case["query_words"] == case["R"] * case["qh"] * h
        assert case["maps"] == 512 + (case["C"] + 63) // 64 + 4
        assert case["outsize"] == case["query_words"] * (3 if case["state"] else 1)
        assert case["validrows"] == (
            max(0, min(active, case["R"], case["C"] - base))
            if 0 < active <= case["R"] and base >= 0
            else 0
        )
        assert case["length"] == (base + case["validrows"] if case["validrows"] else 0)
        cases[name] = case
    assert cases
    return list(cases.values())


if __name__ == "__main__":
    import sys
    from attention_reference import history_key, history_value

    source = Path(sys.argv[1]).read_text()
    Path(sys.argv[2]).write_text(
        migrate(
            source,
            derive_cases(source),
            history_key,
            history_value,
            bridge="--setup-bridge" in sys.argv[3:],
        )
    )
