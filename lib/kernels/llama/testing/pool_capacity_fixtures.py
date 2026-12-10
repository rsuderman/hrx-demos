#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exercise the existing independent arena oracle with larger physical pools.

Logical context remains512; both physical capacities differ from it. Map the
first logical page to the highest physical page. Existing partial1 cases touch
its final token in the last layer, comparing every K/V and guard byte.
"""

import argparse
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=int, choices=[576, 768], required=True)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pool = args.pool
    elements = 4 * pool * 1024 + 32
    programs = args.programs.read_text().replace(
        "@loomify.attention.pool_capacity = 512",
        f"@loomify.attention.pool_capacity = {pool}",
    )
    checks = args.checks.read_text().replace("2097184", str(elements))
    checks = checks.replace(
        "%mv1 = scalar.constant 1 : i32",
        f"%mv1 = scalar.constant {pool // 64 - 1} : i32",
    )
    reference = args.reference.read_text().replace("2097184", str(elements))
    reference = reference.replace("2097183", str(elements - 1))
    reference = reference.replace(
        "index.constant 524288", f"index.constant {pool * 1024}"
    )
    reference = reference.replace(
        "range(%mapped0, 0, 7)", f"range(%mapped0, 0, {pool // 64 - 1})"
    )
    # These fixture units normally link separately. Combining their checks in
    # one generated module must omit the matching forward declarations.
    checks = re.sub(
        r"^(?:command\.decl @region\.pooled\.[^\n]*|func\.decl @region_reference[^\n]*)\n",
        "",
        checks,
        flags=re.MULTILINE,
    )
    args.output.write_text(programs + reference + checks)


if __name__ == "__main__":
    main()
