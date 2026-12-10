# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Private GPU setup for guarded gated-FFN correctness routes only.

The input is the existing cached CPU fixture. Its mathematical reference and
commands stay independent; only hardware setup and exact owner observation change.
"""

from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).parents[2] / "projection/testing/matrix"))
import private_setup as gpu

BLOCK = {12: 144, 13: 176, 14: 210}


def definition(text, kind, name):
    match = re.search(
        r"^" + re.escape(kind + " @" + name) + r"\s*[({][^\n]*\n.*?^}",
        text,
        re.M | re.S,
    )
    assert match, (kind, name)
    return match[0]


def scalar(text, name):
    match = re.search(
        r"%" + re.escape(name) + r"\s*=\s*index.constant (\d+)\s*:\s*index", text
    )
    assert match, name
    return int(match[1])


def weight_pattern(tag, role):
    """Independent physical blocks: four channel phases, repeated over K."""
    result = bytearray()
    for column in range(4):
        factor = column + 1 if role == "gate" else 4 - column
        scale = struct.pack("<e", factor / (4096 if role == "gate" else 8192))
        if tag == 12:
            result += (
                scale
                + bytes(2)
                + bytes([1] * 4 + [0] * 4 + [1] * 4)
                + bytes([17] * 128)
            )
        elif tag == 13:
            result += (
                scale
                + bytes(2)
                + bytes([1] * 4 + [0] * 4 + [1] * 4)
                + bytes(32)
                + bytes([17] * 128)
            )
        else:
            assert tag == 14
            result += bytes([17] * 128 + [170] * 64 + [1] * 16) + scale
    assert len(result) == 4 * BLOCK[tag]
    return bytes(result)


def descriptors(text):
    result = []
    for match in re.finditer(
        r"^check.scenario @(paired_\S+)_(fused|baseline)\s*{", text, re.M
    ):
        name, route = match.groups()
        command = definition(text, "command.def", name + "." + route)
        r, c, k, n = (scalar(command, key) for key in ("R", "C", "K", "N"))
        tags = re.fullmatch(r"paired_canonical_g(\d+)_u(\d+)_r\d+_k\d+_n\d+", name)
        gt, ut = map(int, tags.groups()) if tags else (12, 12)
        assert tags or name == f"paired_q4_r{r}_c{c}_k{k}_n{n}"
        assert gt in BLOCK and ut in BLOCK and 1 <= r <= c <= 512 and r <= 16
        assert k % 256 == 0 and 256 <= k <= 5120 and 1 <= n <= 17408
        w = k * n // 256 * max(BLOCK[gt], BLOCK[ut])
        assert w % 4 == 0 and w + 512 <= 134217728
        case = definition(text, "check.scenario", name + "_" + route)
        for role, kind, size in [
            ("input_owner", "f32", c * k + 8),
            ("gate_owner", "i8", w + 512),
            ("up_owner", "i8", w + 512),
            ("owner", "f32", c * n + 8),
        ]:
            assert re.search(
                r"%"
                + role
                + r"\s*=\s*check.generate.fill value\("
                + (
                    r"-77.0"
                    if role == "input_owner"
                    else r"-99.0" if role == "owner" else r"0"
                )
                + r"\)\s*:\s*tensor<"
                + str(size)
                + r"x"
                + kind
                + r">",
                case,
            ), (name, role)
        assert "atol(0.0001) rtol(0.0001) nan(same)" in case
        init = definition(text, "func.def", name + ".init.body")
        unit = "0.0" if n == 512 else "0.9921875"
        assert re.search(
            r"%u\s*=\s*scalar.constant " + re.escape(unit) + r"\s*:\s*f32", init
        )
        assert re.search(r"%rn\s*=\s*index.constant " + str(r) + r"\s*:\s*index", init)
        expected = definition(text, "func.def", "reference." + name)
        assert (
            "%input," not in expected.split("{", 1)[1]
            and "%gate," not in expected.split("{", 1)[1]
            and "%up," not in expected.split("{", 1)[1]
        )
        result.append(
            dict(
                name=name,
                route=route,
                R=r,
                C=c,
                K=k,
                N=n,
                GT=gt,
                UT=ut,
                W=w,
                O=c * n,
                case=case,
            )
        )
    assert len(result) == 37, len(result)
    return result


def roles(case):
    r, c, k, n, w = (case[key] for key in ("R", "C", "K", "N", "W"))
    data = [
        dict(
            role="input",
            size=4 * (c * k + 8),
            offset=16,
            initialized=r * k * 4,
            row=k * 4,
            block=4,
            period=16,
            symbol="input_zero" if n == 512 else "input_normal",
            kind="f32",
            count=c * k,
        )
    ]
    for role, tag in [("gate", case["GT"]), ("up", case["UT"])]:
        row = k // 256 * BLOCK[tag]
        data.append(
            dict(
                role=role,
                size=w + 512,
                offset=256,
                initialized=n * row,
                row=row,
                block=BLOCK[tag],
                period=4,
                symbol=role + str(tag),
                kind="i8",
                count=w,
            )
        )
    for item in data:
        item["chunks"] = (item["size"] + 4095) // 4096
    return data


def parity_descriptors(text, guarded):
    by_name = {case["name"]: case for case in guarded}
    result = []
    for match in re.finditer(r"^check.scenario @(paired_\S+)_parity\s*{", text, re.M):
        name = match[1]
        case = dict(by_name[name], route="parity")
        case["case"] = definition(text, "check.scenario", name + "_parity")
        assert case["N"] != 13
        assert case["case"].count("check.expect") == 1
        assert f"tensor<{case['R']*case['N']}xi32>" in case["case"]
        expected = definition(text, "func.def", name + ".parity_expected")
        body = expected.split("{", 1)[1]
        # The retained CPU oracle writes only flags. Its other arguments can be
        # compact observation buffers without creating an input-derived golden.
        assert not re.search(r"%(?:input|gate|up|output)\b", body)
        result.append(case)
    assert len(result) == 18, len(result)
    return result


def wrapper(case, bridge):
    name = case["name"]
    route = case["route"]
    o = case["O"]
    data = roles(case)
    parity = route == "parity"
    assert not (parity and bridge)
    symbol = name + "." + route + ".gpu_setup"
    args = "%input:buffer,%gate:buffer,%up:buffer,"
    args += "%flags:buffer" if parity else "%output:buffer,%owner:buffer"
    if bridge:
        args += ",%input_owner:buffer,%gate_owner:buffer,%up_owner:buffer"
    text = f"command.def @{symbol}() launch({args}) {{\n"
    for item in data:
        role, size, offset = (item[key] for key in ("role", "size", "offset"))
        bits = (
            struct.unpack("<i", struct.pack("<f", -77.0))[0] if role == "input" else 0
        )
        text += f""" %{role}_bytes=index.constant {size}:offset
 %{role}_root=buffer.alloca<global> align(256) %{role}_bytes:buffer
 %{role}_origin=index.constant {offset}:offset
 %{role}_payload=buffer.view %{role}_root[%{role}_origin]:buffer -> view<{item['count']}x{item['kind']}>
 %{role}_words=index.constant {size//4}:index
 %{role}_poison=scalar.constant {bits}:i32
 kernel.launch @fixture.private_setup.fill[%{role}_words](%{role}_words,%{role}_poison,%{role}_root):[index](index,i32,buffer)
"""
    text += f""" %outbytes=index.constant {(o+8)*4}:offset
 %outroot=buffer.alloca<global> align(256) %outbytes:buffer
 %outoffset=index.constant 16:offset
 %outpayload=buffer.view %outroot[%outoffset]:buffer -> view<{o}xf32>
 %outwords=index.constant {o+8}:index
 %outpoison=scalar.constant {struct.unpack('<i',struct.pack('<f',-99.0))[0]}:i32
 kernel.launch @fixture.private_setup.fill[%outwords](%outwords,%outpoison,%outroot):[index](index,i32,buffer)
 kernel.launch @{name}.init[](%input_payload,%gate_payload,%up_payload):[](view<{case['C']*case['K']}xf32>,view<{case['W']}xi8>,view<{case['W']}xi8>)
 command.launch @{name}.{route}(%input_payload,%gate_payload,%up_payload,%outpayload{',%flags' if parity else ''}):(view<{case['C']*case['K']}xf32>,view<{case['W']}xi8>,view<{case['W']}xi8>,view<{o}xf32>{',buffer' if parity else ''})
"""
    for item in data:
        role = item["role"]
        if bridge:
            # Clear only the actual export destination. The independent host arm
            # still contains the original initializer's exact full owner bytes.
            text += f""" %{role}_export_words=index.constant {item['size']//4}:index
 %{role}_export_poison=scalar.constant -2061757502:i32
 kernel.launch @fixture.private_setup.fill[%{role}_export_words](%{role}_export_words,%{role}_export_poison,%{role}_owner):[index](index,i32,buffer)
 kernel.launch @fixture.private_setup.copy[%{role}_export_words](%{role}_export_words,%{role}_root,%{role}_owner):[index](index,buffer,buffer)
"""
        else:
            for key in ("size", "offset", "initialized", "row", "block", "period"):
                text += f" %{role}_{key}=index.constant {item[key]}:index\n"
            operands = ",".join(
                "%" + role + "_" + key
                for key in ("size", "offset", "initialized", "row", "block", "period")
            )
            text += f" kernel.launch @fixture.gated_private.check_{item['symbol']}[%{role}_size]({operands},%{role}_root,%{role}):[index](index,index,index,index,index,index,buffer,buffer)\n"
    if not parity:
        text += " kernel.launch @fixture.private_setup.copy[%outwords](%outwords,%outroot,%owner):[index](index,buffer,buffer)\n"
    text += " command.return\n}\n"
    text += f"func.def @{symbol}.expected({args}) {{\n"
    if parity:
        text += f" func.call @{name}.parity_expected(%input,%gate,%up,%flags,%flags):(buffer,buffer,buffer,buffer,buffer) -> ()\n"
    else:
        text += f" func.call @reference.{name}(%input,%gate,%up,%output):(buffer,buffer,buffer,buffer) -> ()\n"
    if not bridge:
        text += " %zero_origin=index.constant 0:offset\n %zero=scalar.constant 0:i32\n"
        for item in data:
            role = item["role"]
            text += f" %{role}_bytes=index.constant {item['chunks']*4}:offset\n buffer.fill %zero,%{role}[%zero_origin],%{role}_bytes:i32\n"
    return text + " func.return\n}\n", symbol


def gpu_case(case, symbol):
    o = case["O"]
    data = roles(case)
    text = f"check.scenario @{case['name']}_{case['route']} {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    for item in data:
        text += f"  %{item['role']}=check.generate.fill value(-77):tensor<{item['chunks']}xi32>\n"
    types = ",".join(f"tensor<{item['chunks']}xi32>" for item in data)
    if case["route"] == "parity":
        size = case["R"] * case["N"]
        text += f"""  %flags=check.generate.fill value(-1):tensor<{size}xi32>
  check.compare<@{symbol},@{symbol}.expected>(%input,%gate,%up,%flags):({types},tensor<{size}xi32>)->() {{
   check.expect.bitwise actual(%flags) expected(%flags):tensor<{size}xi32>
"""
    else:
        text += f"""  %owner=check.generate.fill value(-99.0):tensor<{o+8}xf32>
  %output=check.tensor.view %owner offset(16):tensor<{o+8}xf32> -> tensor<{o}xf32>
  check.compare<@{symbol},@{symbol}.expected>(%input,%gate,%up,%output,%owner):({types},tensor<{o}xf32>,tensor<{o+8}xf32>)->() {{
   check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same):tensor<{o+8}xf32>,tensor<{o+8}xf32>
"""
    for item in data:
        text += f"   check.expect.bitwise actual(%{item['role']}) expected(%{item['role']}):tensor<{item['chunks']}xi32>\n"
    return text + "  }\n }\n check.return\n}\n"


def bridge_case(case, symbol):
    original = case["case"]
    line = next(line for line in original.splitlines() if "check.compare<" in line)
    o = case["O"]
    c = case["C"]
    k = case["K"]
    w = case["W"]
    replacement = line.replace(
        "@" + case["name"] + "." + case["route"] + ",@reference." + case["name"],
        "@" + symbol + ",@" + symbol + ".expected",
    )
    replacement = replacement.replace(
        "(%input,%gate,%up,%output)",
        "(%input,%gate,%up,%output,%owner,%input_owner,%gate_owner,%up_owner)",
    )
    end = f"tensor<{o}xf32>) -> ()"
    assert end in replacement, (case["name"], replacement)
    replacement = replacement.replace(
        end,
        f"tensor<{o}xf32>,tensor<{o+8}xf32>,tensor<{c*k+8}xf32>,tensor<{w+512}xi8>,tensor<{w+512}xi8>) -> ()",
    )
    assert "@" + symbol in replacement and replacement != line
    return original.replace(line, replacement)


def migrate(text, mode):
    assert mode in ("gpu", "bridge", "bridge_large")
    cases = descriptors(text)
    if mode == "gpu":
        cases += parity_descriptors(text, cases)
    bridge = mode != "gpu"
    extra = [gpu.owner_kernels()]
    seen = set()
    if bridge:
        # The original CPU scenarios/generator remain available in gated_{text,bc}.
        result = re.sub(r"^check.scenario @[^\n]+\n.*?^}", "", text, flags=re.M | re.S)
    else:
        result = text
    count = 0
    for case in cases:
        if bridge:
            if case["route"] != "fused":
                continue
            identity = (
                case["R"],
                case["C"],
                case["K"],
                case["N"],
                case["GT"],
                case["UT"],
            )
            small = identity in (
                (1, 1, 256, 256, 12, 12),
                (1, 1, 256, 256, 13, 13),
                (1, 1, 256, 256, 14, 14),
                (3, 4, 256, 256, 13, 12),
                (1, 1, 256, 512, 12, 12),
            )
            large = identity == (1, 4, 5120, 17408, 12, 12)
            if not (small if mode == "bridge" else large):
                continue
        for item in roles(case):
            key = item["symbol"]
            if bridge or key in seen:
                continue
            seen.add(key)
            bank = (
                b"".join(
                    struct.pack(
                        "<f",
                        (r + 1)
                        * (-1 if r % 2 else 1)
                        * (0.0 if case["N"] == 512 else 0.9921875),
                    )
                    for r in range(16)
                )
                if item["role"] == "input"
                else weight_pattern(
                    case["GT"] if item["role"] == "gate" else case["UT"], item["role"]
                )
            )
            fill = struct.pack("<f", -77.0) if item["role"] == "input" else bytes(4)
            extra.append(
                gpu.periodic_byte_checker(
                    "fixture.gated_private.check_" + key, bank, fill
                )
            )
        command, symbol = wrapper(case, bridge)
        extra.append(command)
        new = bridge_case(case, symbol) if bridge else gpu_case(case, symbol)
        if bridge:
            extra.append(new)
        else:
            result = result.replace(case["case"], new, 1)
        count += 1
    assert count == ({"gpu": 55, "bridge": 5, "bridge_large": 1}[mode]), count
    # GPU correctness wrappers are deliberately excluded from performance subjects.
    result = re.sub(r"^check.benchmark[^\n]*\n", "", result, flags=re.M)
    return result + "\n" + "\n".join(extra)


if __name__ == "__main__":
    source, destination, mode = sys.argv[1:]
    Path(destination).write_text(migrate(Path(source).read_text(), mode))
