# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Raw F32 matrix routing reuses guarded raw-storage witnesses and scalar oracle."""

from pathlib import Path
import sys
from f16_rows_fixtures import fixture

text = "template.decl @llm.projection.matrix(%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)\n"
bits = (0x3F800001, 0xBF800003, 0x3F000001, 0x00800000, 0x80000000, 0xC0200001)
for rows in (1, 17):
    for active in sorted({-1, 0, 1, rows // 2, rows, rows + 1}):
        text += fixture(rows, 1536, 7, active, route="matrix", tag=0, bits=bits)
Path(sys.argv[1]).write_text(text)
