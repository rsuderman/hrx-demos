# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent H512 staged-half oracle; budgets derive only from fixture inputs.

No generated or observed device outputs enter this reference.
"""

import math
import struct


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def gamma(n):
    nu = n * 2**-24
    assert nu < 1
    return nu / (1 - nu)


def dot(a, b):
    parts = []
    for begin in range(0, len(a), 128):
        s = 0.0
        for x, y in zip(a[begin : begin + 128], b[begin : begin + 128]):
            # MMA contracts each half product directly into F32. Half*half
            # has <=22 significant bits: its exact product fits normal F32.
            s = f32(s + x * y)
        parts.append(s)
    s = parts[0]
    for p in parts[1:]:
        s = f32(s + p)
    return s


def online_values(scores, values, *, tiled, key_origin=0, columns=None):
    """Independent online softmax/PV, including a masked aligned first tile.

    Only complete leading masked tiles are omitted. Within the first tile,
    masked entries have probability zero and zero staged values. Restricting
    columns is exact when a fixture explicitly repeats logical value columns.
    """
    assert len(scores) == len(values) > 0
    width = len(values[0])
    assert all(len(v) == width for v in values)
    columns = tuple(range(width)) if columns is None else tuple(columns)
    assert columns and all(0 <= d < width for d in columns)
    leading = key_origin % 16 if tiled else 0
    scores = [None] * leading + list(scores)
    values = [(0.0,) * width] * leading + list(values)
    m, denominator = -3e38, 0.0
    numerator = [0.0] * len(columns)
    step = 16 if tiled else 1
    for begin in range(0, len(scores), step):
        tile = scores[begin : begin + step]
        new_m = max(m, *(s for s in tile if s is not None))
        alpha = f32(math.exp(f32(m - new_m)))
        probabilities = [
            0.0 if s is None else f32(math.exp(f32(s - new_m))) for s in tile
        ]
        denominator = f32(f32(denominator * alpha) + f32(math.fsum(probabilities)))
        for index, d in enumerate(columns):
            a = f32(numerator[index] * alpha)
            for probability, value in zip(probabilities, values[begin : begin + step]):
                a = f32(a + (f16(probability) if tiled else probability) * value[d])
            numerator[index] = a
        m = new_m
    return [f32(x / denominator) for x in numerator]


def reference(query, keys, values, *, tiled, key_origin=0):
    assert len(query) in (256, 512) and len(keys) == len(values) > 0
    assert all(len(k) == len(v) == len(query) for k, v in zip(keys, values))
    q = [f16(x) for x in query] if tiled else query
    return online_values(
        [dot(q, k) for k in keys], values, tiled=tiled, key_origin=key_origin
    )


def bounds(query, keys, values, *, key_origin=0, key_count=None, scale=1.0):
    assert all(abs(x) <= 8 for x in query)
    assert all(abs(x) <= 2 for k in keys for x in k)
    vmax = max(abs(x) for v in values for x in v)
    assert vmax <= 1
    qh = [f16(x) for x in query]
    cast = max(
        math.fsum(abs(k) * abs(q - h) for q, h, k in zip(query, qh, key))
        for key in keys
    )
    sums = max(math.fsum(abs(q * k) for q, k in zip(qh, key)) for key in keys)
    width = len(query)
    assert width in (256, 512)
    score_round = (gamma(width) + gamma(width // 128 - 1)) * sums
    if scale != 1.0:
        cast *= abs(scale)
        score_round = abs(scale) * (score_round + gamma(1) * (sums + score_round))
        sums *= abs(scale)
    # A fixture may provide each distinct logical row once for maxima, but
    # error propagation still uses the full visible multiplicity and alignment.
    key_count = len(keys) if key_count is None else key_count
    assert key_count >= len(keys) and key_count > 0
    tiles = (key_count + key_origin % 16 + 15) // 16
    # c1ff's scalar/vector expf<afn> lowers to x*log2(e), v_exp_f32.
    # AMD LLVM AMDGPUUsage documents 1ULP exp2 accuracy. Account separately
    # for constant/multiply/subtract rounding and every p/alpha evaluation.
    # Both device and reference trajectories are covered, not just one.
    # A bounds finite nonpositive exp arguments; -3e38 initial alpha is zero.
    A = 2 * (sums + score_round)
    assert A <= 80, "fixture exponent inputs must stay in normal-F32 range"
    log2e = f32(math.log2(math.e))
    exponent_error = A * abs(log2e - math.log2(math.e)) + gamma(1) * A * abs(log2e)
    eta = math.expm1(A * gamma(1) + math.log(2) * exponent_error) + 4 * 2**-24
    # Each expanded online weight traverses <=tiles alpha/p exponentials.
    # gamma count overbounds PV, denominator, rescale, subtraction/divide.
    arithmetic = gamma(4 * key_count + 8 * tiles + 4)
    e = (
        math.exp(4 * score_round)
        * (1 + eta) ** (2 * (tiles + 1))
        * (1 + arithmetic) ** 2
        - 1
    )
    assert e < 1, "fixture denominator error bound must remain below1"
    half = 2**-11 + key_count * 2**-25
    # Two independently rounded probability trajectories can straddle an
    # F16 midpoint. Smooth softmax sensitivity ALONE does not bound the jump.
    jump = 2 * half * (1 + e)
    # |N|<=Vmax*D*(1+half). Bound signed numerator error absolutely and
    # denominator perturbation relatively, then divide by D*(1-e).
    conformance = vmax * ((e + jump) + (1 + half) * e) / (1 - e)
    conformance += vmax * gamma(3) * (1 + half) / (1 - e)
    probability_cast = vmax * half
    cast_drift = vmax * min(2, math.expm1(2 * cast))
    drift = cast_drift + probability_cast + 2 * conformance
    if key_count == 1:
        # Every active probability is exactly1, alpha0, denominator1:
        # both scalar and tile return the one F16 value exactly.
        conformance = drift = probability_cast = 0.0
    return dict(
        query_cast_logit_bound=cast,
        score_rounding_bound=score_round,
        exp_relative_per_call=eta,
        expanded_weight_relative=e,
        conformance_absolute=conformance,
        scalar_drift_absolute=drift,
        probability_cast_absolute=probability_cast,
    )


def self_check():
    summaries = []
    for length in [1, 15, 16, 17, 65]:
        keys = [
            [
                f16(((i * 3 + t * 5) % 9 - 4) / 32) if i % 16 < 2 else 0.0
                for i in range(512)
            ]
            for t in range(length)
        ]
        values = [
            [f16(((i * 7 + t * 3) % 17 - 8) / 16) for i in range(512)]
            for t in range(length)
        ]
        for non_dyadic in [False, True]:
            q = [
                f32((i % 7 - 3) * (0.1 if non_dyadic else 0.125)) if i % 16 < 2 else 0.0
                for i in range(512)
            ]
            a = reference(q, keys, values, tiled=False)
            b = reference(q, keys, values, tiled=True)
            budget = bounds(q, keys, values)
            drift = max(abs(x - y) for x, y in zip(a, b))
            assert all(math.isfinite(x) for x in a + b)
            assert drift <= budget["scalar_drift_absolute"]
            if length == 1:
                assert a == b == values[0]
            summaries.append(
                dict(
                    keys=length,
                    nondyadic_query=non_dyadic,
                    observed_cpu_policy_drift=drift,
                    **budget,
                )
            )
    return summaries


if __name__ == "__main__":
    import json

    print(json.dumps(self_check(), indent=2))
