#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Literal codec bindings for the shared grouped matrix owner.

Only codec identity and activation are specialized here. Geometry and all
arithmetic remain in the one maintained grouped matrix/panel implementation.
"""

from pathlib import Path
import sys

CODECS = (12, 13, 14, 8, 6, 39)
PARAMS = [
    (name, "index")
    for name in (
        "G",
        "M",
        "K",
        "N",
        "X",
        "T",
        "Q",
        "R",
        "GB",
        "UB",
        "tag",
        "up_tag",
        "kind",
    )
] + [
    ("tiles", "view<[%Q]xi32>"),
    ("map", "view<[%G]xi32>"),
    ("input", "view<[%R]x[%K]xf16>"),
    ("factors", "view<[%R]x2xf32>"),
    ("gate", "view<[%GB]xi8>"),
    ("up", "view<[%UB]xi8>"),
    ("output", "view<[%G]x[%N]xf32>"),
]
DEVICE = [
    (name, "index") for name in ("G", "M", "K_arg", "N_arg", "X_arg", "T_arg")
] + [
    (name, "buffer")
    for name in ("tiles", "map", "input", "factors", "gate", "up", "output")
]


def signature(params):
    return ", ".join(f"%{name}: {ty}" for name, ty in params)


def generate(gated=False):
    suffix = "_large" if gated else ""
    launch_name = "launch" + suffix
    params = (
        PARAMS[:13]
        + ([("minimum", "index"), ("selection_count", "view<3xi32>")] if gated else [])
        + PARAMS[13:]
    )
    result = [
        "// Copyright 2026 AMD ROCm Software\n// SPDX-License-Identifier: MIT\n// Generated literal bindings; see grouped_generic.py.\n"
    ]
    result.append("target.decl @llm.platform.projection.scaled_f16.wave32\n")
    roles = (
        [(n, "index") for n in ("G", "M", "K", "N", "X", "T", "tag", "up_tag", "kind")]
        + [(n, "offset") for n in ("row", "up_row", "expert", "up_expert", "up_base")]
        + [
            (n, "buffer")
            for n in (
                "tiles",
                "map",
                "input",
                "factors",
                "gate",
                "up",
                "bias",
                "up_bias",
                "output",
            )
        ]
    )
    result.append(
        f"template.decl @llm.platform.experts.grouped_half.roles.body({signature(roles)})\n"
    )
    result.append(
        "template.decl @llm.ffn.grouped_generic.row_bytes(%tag: index, %width: index) -> (offset)\n"
    )
    if gated:
        # Common declarations already precede the ordinary bindings in this module.
        result = []
    result.append(
        f"template.decl @llm.ffn.grouped_generic.{launch_name}({signature(params)})\n"
    )
    if gated:
        result.append(
            "func.decl pure @llm.experts.selected_launch_count(%groups:index,%M:index,%minimum:index,%large:i1,%active:i32)->(index)\n"
        )
    cases = [(g, u, 4) for g in CODECS for u in CODECS] + [(d, d, 0) for d in CODECS]
    for tag, up_tag, kind in cases:
        name = f"llm.platform.experts.grouped_generic.t{tag}_u{up_tag}_k{kind}{suffix}"
        workload = "%G: index, %N: index" + (
            ", %M: index, %minimum: index, %selection_count: view<3xi32>"
            if gated
            else ""
        )
        selection = ""
        columns = "%columns"
        if gated:
            selection = """  %large = scalar.constant true : i1
  %active = view.load %selection_count[0] : view<3xi32> -> i32
  %selected = func.call pure @llm.experts.selected_launch_count(%columns, %M, %minimum, %large, %active) : (index, index, index, i1, i32) -> (index)
  %bounded = index.assume %selected [range(%selected, 0, 65535)] : index
"""
            columns = "%bounded"
        result.append(f"""
kernel.def target(@llm.platform.projection.scaled_f16.wave32) @{name}({workload}) {{
  %one = index.constant 1 : index
  %tile = index.constant 64 : index
  %threads = index.constant 256 : index
  %rows = index.div %G, %tile : index
  %columns = index.div %N, %tile : index
{selection}  kernel.launch.config workgroups({columns}, %rows, %one) workgroup_size(%threads, %one, %one) : index
}} launch({signature(DEVICE)}) {{
  %K = index.assume %K_arg [range(%K_arg, 512, 3072), multiple_of(%K_arg, {256 if tag in (12, 13, 14) or up_tag in (12, 13, 14) else 64})] : index
  %N = index.assume %N_arg [range(%N_arg, 512, 3072), multiple_of(%N_arg, 64)] : index
  %X = index.assume %X_arg [range(%X_arg, 32, 256), multiple_of(%X_arg, 32)] : index
  %T = index.assume %T_arg [range(%T_arg, 4, 8), multiple_of(%T_arg, 2)] : index
  %tag = index.constant {tag} : index
  %up_tag = index.constant {up_tag} : index
  %kind = index.constant {kind} : index
  %row = template.apply<@llm.ffn.grouped_generic.row_bytes>(%tag, %K) : (index, index) -> (offset)
  %up_row = template.apply<@llm.ffn.grouped_generic.row_bytes>(%up_tag, %K) : (index, index) -> (offset)
  %expert = index.scale %N, %row : index, offset -> offset
  %up_expert = index.scale %N, %up_row : index, offset -> offset
  %up_base = index.constant 0 : offset
  template.apply<@llm.platform.experts.grouped_half.roles.body>(%G, %M, %K, %N, %X, %T, %tag, %up_tag, %kind, %row, %up_row, %expert, %up_expert, %up_base, %tiles, %map, %input, %factors, %gate, %up, %tiles, %tiles, %output) : ({', '.join(ty for _, ty in roles)})
  kernel.return
}}

template.def<@llm.ffn.grouped_generic.{launch_name}> @llm_grouped_generic_t{tag}_u{up_tag}_k{kind}{suffix}({signature(params)}) where [eq(%tag, {tag}), eq(%up_tag, {up_tag}), eq(%kind, {kind})] {{
  kernel.launch @{name}[%G, %N{", %M, %minimum, %selection_count" if gated else ""}]({', '.join('%'+n.removesuffix('_arg') for n, _ in DEVICE)}) : [index, index{", index, index, view<3xi32>" if gated else ""}]({', '.join(dict(PARAMS)[n.removesuffix("_arg")] for n, _ in DEVICE)})
  template.return
}}
""")
    return "".join(result)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(generate() + generate(True))
