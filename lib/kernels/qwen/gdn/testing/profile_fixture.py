# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Scale independent 48-head witnesses to 64 heads without changing algebra."""

import re
import sys
from pathlib import Path

# Dimensions, allocation guards and byte offsets in the existing scalar
# recurrence/convolution/normalization fixtures. No production source is read.
values = {
    48: 64,
    192: 256,
    384: 512,
    6144: 8192,
    10240: 12288,
    12288: 16384,
    18432: 24576,
    18496: 24640,
    20480: 24576,
    24576: 32768,
    30720: 36864,
    30848: 36992,
    40960: 49152,
    49152: 65536,
    51200: 61440,
    81920: 98304,
    98304: 131072,
    122880: 147456,
    786432: 1048576,
    786560: 1048704,
    73728: 98304,
    123136: 147712,
    3145984: 4194560,
}
pattern = re.compile(r"(?<![0-9.])(" + "|".join(map(str, values)) + r")(?![0-9.])")
assert len(sys.argv) == 7
for source, target in zip(sys.argv[1::2], sys.argv[2::2]):
    text = Path(source).read_text()
    Path(target).write_text(pattern.sub(lambda m: str(values[int(m[0])]), text))
