# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent vectorized Q4/Q5/Q6 wire oracle, scalar-anchored before use.

Only test helpers are imported. F64 dots operate on exact staged half operands;
no runtime or production codec is used. Q5 high bits follow ggml-quants.c.
"""

import numpy as np


def decode(wire, tag, width, outputs, scalar):
    size = {12: 144, 13: 176, 14: 210}[tag]
    blocks = np.frombuffer(wire, dtype=np.uint8).reshape(-1, size)
    k = np.arange(256)
    if tag in (12, 13):
        group, lane = k // 32, k % 32
        scales = blocks[:, 4:16].astype(np.int32)
        g = np.arange(8)
        sc = np.empty((len(blocks), 8), dtype=np.int32)
        mn = np.empty_like(sc)
        sc[:, :4], mn[:, :4] = scales[:, :4] & 63, scales[:, 4:8] & 63
        sc[:, 4:] = (scales[:, 8:12] & 15) | ((scales[:, :4] >> 6) << 4)
        mn[:, 4:] = (scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32)
        minimum = blocks[:, 2:4].copy().view("<f2").astype(np.float32)
        ds = (d * sc.astype(np.float32)).astype(np.float16).astype(np.float64)[:, group]
        bs = (
            (-minimum * mn.astype(np.float32))
            .astype(np.float16)
            .astype(np.float64)[:, group]
        )
        origin = 48 if tag == 13 else 16
        code = (blocks[:, origin + (group // 2) * 32 + lane] >> (4 * (group % 2))) & 15
        if tag == 13:
            code = code | (((blocks[:, 16 + lane] >> group) & 1) << 4)
    else:
        half, within = k // 128, k % 128
        quarter, lane = within // 32, within % 32
        low = blocks[:, half * 64 + (quarter % 2) * 32 + lane]
        high = blocks[:, 128 + half * 32 + lane]
        code = ((low >> (4 * (quarter // 2))) & 15) | (
            ((high >> (2 * quarter)) & 3) << 4
        )
        signed = (
            blocks[:, 192 + half * 8 + quarter * 2 + lane // 16]
            .view(np.int8)
            .astype(np.float32)
        )
        d = blocks[:, 208:210].copy().view("<f2").astype(np.float32)
        product = d * signed
        ds = product.astype(np.float16).astype(np.float64)
        bs = (product * np.float32(-32)).astype(np.float16).astype(np.float64)
    values = (code.astype(np.float64) * ds + bs).astype(np.float16).astype(np.float32)
    # Distinct scalar indexing checks every lane of eight distant real blocks.
    for b in sorted(set(np.linspace(0, len(blocks) - 1, 8, dtype=int))):
        expected = np.array(
            [scalar(bytes(blocks[b]), tag, j) for j in range(256)], dtype=np.float32
        )
        assert np.array_equal(values[b].view(np.uint32), expected.view(np.uint32)), (
            tag,
            int(b),
        )
    return values.reshape(outputs, width)


def matrix(inputs, weights, prepare):
    prepared = [prepare(row) for row in inputs]
    operands = np.array([p[0] for p in prepared], dtype=np.float64)
    result = (operands @ weights.astype(np.float64).T).astype(np.float32)
    inverse = np.array([p[2] for p in prepared], dtype=np.float32)
    return (result * inverse[:, None]).tolist()


def attention(query, keys, values, scale):
    """F64 independent softmax, with the existing F32 score boundary."""
    scores = (keys @ np.asarray(query, dtype=np.float64)).astype(np.float32)
    scores = (scores * np.float32(scale)).astype(np.float64)
    probability = np.exp(scores - scores.max())
    probability /= probability.sum()
    return (probability @ values).astype(np.float32).tolist()
