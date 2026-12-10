#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete production expert sequence at representative grouped crossovers."""

from pathlib import Path
import sys
import tempfile


def generate(paths, destination, family, rows, distribution="spread"):
    label = family + ("_concentrated" if distribution == "concentrated" else "")
    sys.path.insert(0, str(Path(paths["grouped_half_composition_fixtures.py"]).parent))
    import grouped_half_composition_fixtures as composition

    chunks = []
    with tempfile.TemporaryDirectory() as scratch:
        for policy in ("raw", "selected17", "selected32", "selected64", "same64"):
            selected = policy != "raw"
            minimum = (
                int(policy.removeprefix("selected"))
                if policy.startswith("selected")
                else 64
            )
            output = Path(scratch) / (policy + ".loom")
            composition.generate(
                paths,
                output,
                tokens=rows,
                selected=selected,
                active_cases=(rows,),
                raw_control=not selected,
                families=(family,),
                minimum=minimum,
                balanced_ids=distribution == "spread",
                device_setup=False,
            )
            text = output.read_text()
            case = f"experts_{label}_c{rows}_{policy}"
            old = (
                f"grouped_half_selected_{family}_m{rows}_active{rows}"
                if selected
                else f"grouped_half_complete_{family}_active{rows}"
            )
            text = text.replace(old, case)
            if selected:
                symbol = (
                    "mxfp4_experts_selected"
                    if family == "mxfp4"
                    else (
                        "q4_q5_experts_selected"
                        if family == "gemma4_q5"
                        else "q4_q8_experts_selected"
                    )
                )
                renamed = symbol + "_" + policy
                text = text.replace(
                    "@llm.ffn.grouped_half." + symbol, "@bench.experts." + renamed
                )
                declaration = next(
                    line
                    for line in text.splitlines()
                    if line.startswith("template.decl @bench.experts.")
                )
                signature = declaration.split("(", 1)[1].rsplit(")", 1)[0]
                params = [
                    part.split(":", 1)[0].strip() for part in signature.split(",")
                ]
                types = [part.split(":", 1)[1].strip() for part in signature.split(",")]
                if family == "mxfp4":
                    body = "mxfp4_selected_body"
                    args = [params[0], "%minimum", "%filter_short_window"] + params[1:]
                    argtypes = [types[0], "index", "i1"] + types[1:]
                else:
                    body = "q4_selected_body"
                    args = [params[0], "%minimum", "%q8", "%DB"] + params[1:]
                    argtypes = [types[0], "index", "i1", "index"] + types[1:]
                # Bind only the static policy operand; production owns every launch.
                source = Path(paths["grouped_half_selection.loom"]).read_text()
                text += (
                    "\n"
                    + next(
                        line
                        for line in source.splitlines()
                        if line.startswith(
                            "template.decl @llm.ffn.grouped_half." + body + "("
                        )
                    )
                    + "\n"
                )
                text += f"template.def<@bench.experts.{renamed}> @bench_{renamed}({signature}) where [range(%M,1,512)] {{\n  %minimum=index.constant {minimum}:index\n"
                if family == "mxfp4":
                    text += "  %filter_short_window=scalar.constant false:i1\n"
                else:
                    text += f'  %q8=scalar.constant {"false" if family == "gemma4_q5" else "true"}:i1\n  %DB=index.constant {174456832 if family == "gemma4_q5" else 269615104}:index\n'
                text += (
                    f"  template.apply<@llm.ffn.grouped_half.{body}>("
                    + ",".join(args)
                    + "):("
                    + ",".join(argtypes)
                    + ")\n  template.return\n}\n"
                )
            chunks.append(text)
    seen, lines = set(), []
    for line in "\n".join(chunks).splitlines():
        if line.startswith(("kernel.decl ", "template.decl ")):
            if line in seen:
                continue
            seen.add(line)
        lines.append(line)
    Path(destination).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate(
        {Path(p).name: p for p in sys.argv[1:-4]},
        sys.argv[-4],
        sys.argv[-3],
        int(sys.argv[-2]),
        sys.argv[-1],
    )
