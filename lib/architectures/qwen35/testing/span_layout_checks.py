#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Bounded packed/gapped span witnesses for existing state/cache children."""

from pathlib import Path
import sys

BUFFERS = {
    "epoch0": (1048, "i32", "0"),
    "epoch1": (1048, "i32", "0"),
    "rows": (640, "i32", "0"),
    "qkv": (49152, "f32", "1.0"),
    "inverse": (256, "f32", "0.088388347648318447"),
    "alpha": (128, "f32", "0.0"),
    "beta": (128, "f32", "0.0"),
    "a": (16, "f32", "-1.0"),
    "bias": (16, "f32", "0.0"),
    "state": (4489344, "f32", "0.125"),
    "raw": (16384, "f32", "91.0"),
    "key": (4096, "f32", "0.0"),
    "value": (4096, "f32", "0.0"),
    "gamma": (256, "f32", "1.0"),
    "cache": (1048832, "f16", "-99.0"),
}
CASES = [
    ("single_prefix", 1, 1, 0, 1),
    ("two_prefix", 2, 1, 0, 1),
    ("two_chunks", 2, 2, 0, 1),
    ("two_replay", 2, 2, 0, 2),
    ("gapped_low_level", 2, 1, 1, 1),
    ("zero_spans", 0, 1, 0, 1),
]


def emit():
    out = []
    args = ", ".join("%" + name for name in BUFFERS)
    signature = ", ".join("%" + name + ": buffer" for name in BUFFERS)
    buffer_types = ", ".join("buffer" for _ in BUFFERS)
    tensor_types = ", ".join(f"tensor<{n}x{t}>" for n, t, _ in BUFFERS.values())
    init_names = ["epoch0", "epoch1", "rows", "qkv", "state", "value"]
    init_args = ", ".join("%" + name for name in init_names)
    out.append(
        f"func.decl @span_layout.initialize(%spans: index, %gap: index, {', '.join('%'+n+': buffer' for n in init_names)})\n"
    )
    out.append(
        f"func.decl @span_layout.expected(%spans: index, %steps: index, %gap: index, {signature})\n"
    )
    out.append(
        f"command.decl @span_layout.run(%steps: index, %repeats: index) launch({signature})\n"
    )
    for label, spans, steps, gap, repeats in CASES:
        name = "span_layout." + label
        out.append(f"""func.def @{name}.init({signature}) {{
  %spans = index.constant {spans} : index
  %gap = index.constant {gap} : index
  func.call @span_layout.initialize(%spans, %gap, {init_args}) : (index, index, buffer, buffer, buffer, buffer, buffer, buffer) -> ()
  func.return
}}
command.def @{name}.actual() launch({signature}) {{
  %steps = index.constant {steps} : index
  %repeats = index.constant {repeats} : index
  command.launch @span_layout.run[%steps, %repeats]({args}) : [index, index]({buffer_types})
  command.return
}}
func.def @{name}.expected({signature}) {{
  %spans = index.constant {spans} : index
  %steps = index.constant {steps} : index
  %gap = index.constant {gap} : index
  func.call @span_layout.expected(%spans, %steps, %gap, {args}) : (index, index, index, {buffer_types}) -> ()
  func.return
}}
check.scenario @{name}.case {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
""")
        for arg, (n, kind, fill) in BUFFERS.items():
            if arg == "raw":
                out.append(
                    f"    %raw_owner = check.generate.fill value({fill}) : tensor<16512xf32>\n    %raw = check.tensor.view %raw_owner offset(256) : tensor<16512xf32> -> tensor<16384xf32>\n"
                )
            else:
                out.append(
                    f"    %{arg} = check.generate.fill value({fill}) : tensor<{n}x{kind}>\n"
                )
        # Views observe exact inactive storage independently of numerical budgets.
        views = []

        def view(label, owner, count, at):
            n, kind, _ = BUFFERS.get(owner, (16512, "f32", ""))
            out.append(
                f"    %{label} = check.tensor.view %{owner} offset({at}) : tensor<{n}x{kind}> -> tensor<{count}x{kind}>\n"
            )
            views.append((label, f"tensor<{count}x{kind}>"))

        view("state_prefix", "state", 64, 0)
        view("state_suffix", "state", 64, 17957120)
        for cohort in (0, 2):
            view(f"anchor{cohort}", "state", 1122304, 256 + cohort * 4489216)
        for resident in range(spans, 2):
            cohort = resident * 2 + 1
            view(f"inactive_writer{resident}", "state", 1122304, 256 + cohort * 4489216)
        for cohort in (1, 3):
            for ordinal in range(4):
                view(
                    f"history{cohort}_{ordinal}",
                    "state",
                    18432,
                    256 + cohort * 4489216 + ordinal * 1122304 + 1048576,
                )
        view("raw_prefix", "raw_owner", 64, 0)
        view("raw_suffix", "raw_owner", 64, 65792)
        inactive_raw = range(8) if not spans else ([0, 3, 4] if gap else range(5, 8))
        for row in inactive_raw:
            view(f"raw_inactive{row}", "raw", 2048, row * 2048 * 4)
        view("cache_prefix", "cache", 128, 0)
        view("cache_suffix", "cache", 128, 2097408)
        for resident in range(2):
            positions = set()
            if resident < spans:
                start = 60 if resident == 0 else 0
                length = 5 if spans == 1 or steps == 2 else (2 if resident == 0 else 3)
                positions = {
                    ((1 - p // 64) * 64 + p % 64 if resident == 0 else p)
                    for p in range(start, start + length)
                }
            for ordinal in range(4):
                base = 256 + resident * 1048576 + ordinal * 262144
                view(f"values{resident}_{ordinal}", "cache", 65536, base + 131072)
                begin = 0
                serial = 0
                while begin < 128:
                    if begin in positions:
                        begin += 1
                        continue
                    end = begin + 1
                    while end < 128 and end not in positions:
                        end += 1
                    view(
                        f"keys{resident}_{ordinal}_{serial}",
                        "cache",
                        (end - begin) * 512,
                        base + begin * 1024,
                    )
                    serial += 1
                    begin = end
        # The initializer signature includes all buffers to keep its check call uniform.
        out.append(
            f"    check.generate<@{name}.init>({args}) : ({tensor_types}) -> ()\n"
        )
        out.append(
            f"    check.compare<@{name}.actual, @{name}.expected>({args}) : ({tensor_types}) -> () {{\n"
        )
        for arg in BUFFERS:
            n, kind, _ = BUFFERS[arg]
            typ = f"tensor<{n}x{kind}>"
            if arg in ("state", "raw", "cache"):
                tol = "0.0" if arg == "cache" else "1.0000000000000001e-05"
                out.append(
                    f"      check.expect.approximate actual(%{arg}) expected(%{arg}) atol({tol}) rtol({tol}) nan(same) : {typ}, {typ}\n"
                )
            else:
                views.append((arg, typ))
        for label, typ in views:
            out.append(
                f"      check.expect.bitwise actual(%{label}) expected(%{label}) : {typ}\n"
            )
        out.append("    }\n  }\n  check.return\n}\n")
    return "".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
