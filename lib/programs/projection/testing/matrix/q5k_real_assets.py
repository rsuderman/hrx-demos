#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Prepare guarded full-K Q5_K sampled-column checks from catalog tensor facts.

The scalar oracle decodes physical GGUF bytes independently. Repeated sampled
columns fill one legal 64-column tile; this is not full-model accuracy evidence.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from canonical_fixtures import fixture_config
from preparation_subjects_fixtures import scenario
from q5k_half_fixtures import activation, pack, rounded


def decode(wire):
    staged, original = [], []
    for off in range(0, len(wire), 176):
        d, dm = struct.unpack_from("<ee", wire, off)
        header = wire[off + 4 : off + 16]
        for group in range(8):
            j = group % 4
            if group < 4:
                scale, minimum = header[j] & 63, header[j + 4] & 63
            else:
                scale = (header[j + 8] & 15) | ((header[j] >> 6) << 4)
                minimum = (header[j + 8] >> 4) | ((header[j + 4] >> 6) << 4)
            for lane in range(32):
                low = (
                    wire[off + 48 + (group // 2) * 32 + lane] >> (4 * (group % 2))
                ) & 15
                high = (wire[off + 16 + lane] >> group) & 1
                code = low | (high << 4)
                staged.append(
                    rounded(code * rounded(d * scale) + rounded(-dm * minimum))
                )
                original.append(code * d * scale - dm * minimum)
    return staged, original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("gguf", "tensor-facts", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--tensor", action="append", required=True)
    args = parser.parse_args()
    facts = json.loads(args.tensor_facts.read_text())
    assert Path(facts["source_asset"]).resolve() == args.gguf.resolve()
    assert facts["file_size"] == args.gguf.stat().st_size
    output = args.output
    output.mkdir(exist_ok=False)
    text = [
        fixture_config(tokens=512),
        "template.decl @llm.projection.q5k_matrix(%C:index,%K:index,%N:index,%B:index,%count:buffer,%input:buffer,%w:view<[%B]xi8>,%output:buffer)\n",
    ]
    records = []
    with args.gguf.open("rb") as source:
        for ordinal, name in enumerate(args.tensor):
            tensor = facts["tensors"][name]
            width, columns, one0, one1 = tensor["dims"]
            assert tensor["tag"] == 13 and tensor["rank"] == 2 and one0 == one1 == 1
            rowbytes = width // 256 * 176
            assert rowbytes * columns == tensor["bytes"]
            samples = sorted({0, columns // 2, columns - 1})
            wire, logical, original, identities = [], [], [], []
            for channel in samples:
                offset = tensor["offset"] + channel * rowbytes
                source.seek(offset)
                data = source.read(rowbytes)
                assert len(data) == rowbytes
                half, full = decode(data)
                assert len(half) == width and all(map(math.isfinite, half))
                wire.append(data)
                logical.append(half)
                original.append(full)
                identities.append(
                    {
                        "column": channel,
                        "offset": offset,
                        "size": rowbytes,
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
            capacity, active, padded, outputs = 17, 3, 64, 64
            values = [
                [rounded(activation(r, k)) for k in range(width)] for r in range(active)
            ]
            expected = [
                [math.fsum(x * w for x, w in zip(row, weights)) for weights in logical]
                for row in values
            ]
            mathematical = [
                [
                    math.fsum(activation(r, k) * w for k, w in enumerate(weights))
                    for weights in original
                ]
                for r in range(active)
            ]
            payload = b"".join(wire[c % len(wire)] for c in range(outputs))
            source_bytes = pack(
                [activation(r, k) for r in range(capacity) for k in range(width)], "f"
            )
            expected_bytes = pack(
                [
                    expected[r][c % len(wire)] if r < active else 0.0
                    for r in range(padded)
                    for c in range(outputs)
                ],
                "f",
            )
            label = f"q5k_real_tensor{ordinal}"
            text.append(
                scenario(
                    label,
                    [
                        ("count", "i32", 3, -7),
                        ("input", "f32", capacity * width, -99.0),
                        ("weight", "i8", len(payload), -71),
                        ("product", "f32", padded * outputs, -99.0),
                    ],
                    {
                        "count": struct.pack("<iii", active, 0, 0),
                        "input": source_bytes,
                        "weight": payload,
                    },
                    {"product": expected_bytes},
                    f"""  %zero = index.constant 0 : offset
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {outputs} : index
  %B = index.constant {len(payload)} : index
  %w = buffer.view %weight[%zero] : buffer -> view<{len(payload)}xi8>
  template.apply<@llm.projection.q5k_matrix>(%C,%K,%N,%B,%count,%input,%w,%product) : (index,index,index,index,buffer,buffer,view<{len(payload)}xi8>,buffer)
""",
                    approximate=("product",),
                    inactive=(padded - active) * outputs,
                )
            )
            records.append(
                {
                    "tensor": name,
                    "K": width,
                    "sampled_columns": identities,
                    "active_rows": active,
                    "physical_columns": outputs,
                    "oracle": "independent raw GGUF decode, scaled-half metadata/FMA and input rounding, high precision scalar dot",
                    "max_absolute_change_from_unrounded_mathematical_dot": max(
                        abs(expected[r][c] - mathematical[r][c])
                        for r in range(active)
                        for c in range(len(wire))
                    ),
                }
            )
    (output / "checks.loom").write_text("".join(text))
    (output / "inputs.json").write_text(
        json.dumps(
            {
                "source_asset": str(args.gguf),
                "tensor_facts": str(args.tensor_facts),
                "scope": "full K, three sampled actual columns repeated to 64; deterministic non-dyadic activations; not full-model accuracy",
                "cases": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
