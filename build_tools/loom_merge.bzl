# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Native aggregation for Loom modules whose configuration is supplied later."""

def loom_merge(name, srcs, output_format = "bc", inline_callables = False, declarations = None, canonicalize = False, **kwargs):
    """Merge an exact source/filegroup closure without selecting live roots.

    The caller owns membership. Do not supply a merged product alongside its
    members. Final consumers must strict-link this input with real configuration.
    Text output is useful for exercising the same member set in source fixtures.
    Opt-in callable preparation expands required inline calls before a later
    consumer projects exact symbols, including launch-configuration callees.
    Optional inlining is disabled and symbolic roots remain unselected.
    Opt-in canonicalization and CSE simplify function bodies once during the
    build, before consumers clone and compile the merged module.
    """
    if output_format not in ["bc", "text"]:
        fail("loom_merge output_format must be bc or text")
    if len(srcs) != len({str(src): True for src in srcs}):
        fail("loom_merge contains duplicate source labels")
    linker = "@hrx_system//loom/src/loom/tools/loom-link"
    tools = [linker]
    cmd = "$(execpath %s) $(SRCS) --mode=merge --to=%s --output=$@" % (linker, output_format)
    preparation_passes = []
    if inline_callables:
        preparation_passes.append("--pass='inline-callables{budget=0,hot-budget=0}'")
    if canonicalize:
        preparation_passes.extend(["--pass=canonicalize", "--pass=cse"])
    if preparation_passes:
        optimizer = "@hrx_system//loom/src/loom/tools/loom-opt"
        tools.append(optimizer)
        prepared_format = "bytecode" if output_format == "bc" else "text"
        cmd = "set -o pipefail; $(execpath %s) $(SRCS) --mode=merge --to=bc --output=- | $(execpath %s) %s --to=%s --output=$@" % (linker, optimizer, " ".join(preparation_passes), prepared_format)
    if declarations:
        # The parser resolves references within each input before merge. Keep
        # shared declaration text in one authored file and include it per unit.
        srcs = srcs + ([declarations] if declarations not in srcs else [])
        prefix = "set -euo pipefail; inputs=(); source_maps=(); stage=$$(mktemp -d); trap 'rm -rf \"$$stage\"' EXIT; "
        prefix += "for source in $(SRCS); do if [[ \"$$source\" != \"$(location %s)\" ]]; then " % declarations

        # Fixtures that own common definitions/declarations are self-contained.
        # Preserve their names instead of prepending conflicting declarations.
        prefix += "if [[ \"$$source\" == *.loombc ]] || grep -Eq '^[[:space:]]*config[.](def|decl)[[:space:]]+@loomify[.](model|attention|serving)[.]' \"$$source\"; then inputs+=(\"$$source\"); else "
        prefix += "target=\"$$stage/$${#inputs[@]}.loom\"; cat $(location %s) \"$$source\" > \"$$target\"; inputs+=(\"$$target\"); source_maps+=(\"--source-prefix-map=$$target=$$source\"); fi; fi; done; " % declarations
        cmd = prefix + cmd.replace("$(SRCS)", '"$${source_maps[@]}" "$${inputs[@]}"')
    native.genrule(
        name = name,
        srcs = srcs,
        tools = tools,
        outs = [name + (".loombc" if output_format == "bc" else ".loom")],
        cmd = cmd,
        **kwargs
    )
