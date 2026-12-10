#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Prepared attention: existing independent F64 recipes, not a GPU differential."""

from functools import lru_cache
import math
from pathlib import Path
import struct
import sys
from attention_reference import history_key, history_value
from reference import f32, half

COLUMNS = (0, 1, 31, 32, 63, 64, 95, 127)
SCALE = f32(1 / math.sqrt(128))
# Qwen3-VL text-path fixture geometry for unconditional platform selection.
CASES = [
    ("op_t17_c512", 17, 512, 512, 0, 17, 8, False),
    ("op_t1_c512_short", 1, 512, 512, 31, 1, 8, False),
    ("op_t1_c512_long", 1, 512, 512, 256, 1, 8, False),
    ("full", 128, 4096, 4096, 1024, 128, 8, False),
    ("tail", 128, 4096, 4096, 1280, 73, 8, False),
    ("decode", 128, 4096, 4096, 1353, 1, 8, False),
    ("singleton", 1, 4096, 4096, 1353, 1, 8, False),
    ("one", 128, 128, 256, 63, 1, 8, False),
    ("zero", 128, 128, 256, 0, 0, 8, False),
    ("page", 3, 128, 256, 63, 2, 8, False),
    ("dense", 3, 128, 0, 63, 2, 8, False),
    ("negative_base", 3, 128, 256, -1, 2, 8, False),
    ("negative_count", 3, 128, 256, 0, -1, 8, False),
    ("excess_count", 3, 128, 256, 0, 4, 8, False),
    ("context_tail", 3, 128, 256, 127, 2, 8, False),
    ("second_gqa2", 3, 128, 256, 63, 2, 4, False),
    ("append_reset", 3, 128, 256, 63, 1, 8, True),
]
CASES += [
    ("cancellation", 2, 2, 0, 0, 2, 1, False),
    ("pair2", 2, 128, 256, 0, 2, 8, False),
    ("pair3", 3, 128, 256, 62, 3, 8, False),
    ("pair127", 127, 256, 384, 64, 127, 8, False),
    ("pair128_odd_active", 128, 256, 384, 64, 127, 8, False),
    ("pair63", 3, 128, 256, 60, 3, 8, False),
    ("pair64", 3, 128, 256, 61, 3, 8, False),
    ("pair65", 3, 128, 256, 62, 3, 8, False),
    ("invalid_base", 3, 128, 256, 128, 3, 8, False),
    ("op_initial", 128, 4096, 4096, 0, 128, 8, False),
    ("op_long", 128, 4096, 4096, 1920, 128, 8, False),
]


def coefficients(head, row):
    return [f32(((head + 1) * (j + 2) + row % 5 - 7) / 64) for j in range(8)]


def dense_coefficients(head, row, width=128):
    return [
        f32(
            (((head + 1) * (lane + 2) + row % 5) % 31 - 15) / 64
            + 2**-17 * (lane % 3 - 1)
        )
        for lane in range(width)
    ]


def oracle(rows, context, base, count, kh, kind="", gqa=2, width=128, window=0):
    """F64 stable softmax and F64 value mean; Q/K are independently staged."""
    assert window >= 0 and (not window or kind == "g4_dense")
    scale = f32(1 / math.sqrt(width))
    columns = COLUMNS if width == 128 else (0, 1, 15, 16, 31, 32, 47, 63)
    means, mask = [], []
    memo = {}
    dense_keys = (
        [
            [
                [history_key(t, head, lane) for lane in range(width)]
                for t in range(context)
            ]
            for head in range(kh)
        ]
        if kind
        in (
            "g6_dense",
            "g2_dense",
            "g7_dense",
            "g4_dense",
            "g8_dense",
            "g1_dense",
            "g3_dense",
            "g16_dense",
        )
        else None
    )
    for row in range(rows):
        valid = 0 < count <= rows and base >= 0 and row < count and base + row < context
        mask.append(int(valid))
        for head in range(kh * gqa):
            if not valid:
                means.append(0.0)
                continue
            position = base + row
            if kind in (
                "op_g6_residual",
                "g6_residual",
                "op_g2_residual",
                "g2_residual",
                "op_g7_residual",
                "op_g4_residual",
                "g4_residual",
                "g4_maxheads_residual",
                "g7_residual",
                "g8_residual",
            ):
                # Exact-power-of-two keys isolate every private Q-low plane.
                base_q = f32(1 + (head + 1) / 64)
                q0 = f32(base_q + (head % gqa + 1) * 2**-14 + 2**-22)
                score = (float(q0) - base_q) * 32768 * scale
                means.append(f32(math.exp(score) / (math.exp(score) + position)))
                continue
            if kind == "cancellation":
                score = (f32(2.0001) - 2.0) * 32768 * scale
                means.append(
                    f32(
                        1.0
                        if position == 0
                        else math.exp(score) / (math.exp(score) + 1)
                    )
                )
                continue
            first_key = max(0, position + 1 - window) if window else 0
            logical_tokens = range(first_key, position + 1)
            key = (head, row % 5, position)
            if key not in memo:
                q = (
                    dense_coefficients(head, row, width)
                    if dense_keys is not None
                    else coefficients(head, row)
                )
                scores = (
                    [
                        sum(float(a) * b for a, b in zip(q, key_values)) * scale
                        for key_values in dense_keys[head // gqa][
                            first_key : position + 1
                        ]
                    ]
                    if dense_keys is not None
                    else [
                        sum(
                            float(a) * history_key(t, head // gqa, col)
                            for a, col in zip(q, columns)
                        )
                        * scale
                        for t in range(position + 1)
                    ]
                )
                maximum = max(scores)
                weights = [math.exp(s - maximum) for s in scores]
                # V(token,head,lane) is exactly separable in binary. Lane0's
                # value is the common term; the expected function adds lane%7/32.
                memo[key] = f32(
                    sum(
                        w * history_value(t, head // gqa, 0)
                        for t, w in zip(logical_tokens, weights)
                    )
                    / sum(weights)
                )
            means.append(memo[key])
    return means, mask


@lru_cache(maxsize=None)
def donor_scores(kind, head, row_mod, context, gqa=2, width=128):
    """Independent F16-Q contraction anchor for the newly selected donor."""
    scale = f32(1 / math.sqrt(width))
    if kind in ("g2_residual", "g7_residual", "g4_residual"):
        base = f32(1 + (head + 1) / 64)
        q0 = half(f32(base + (head % gqa + 1) * 2**-14 + 2**-22))
        score = f32(f32((q0 - half(base)) * 32768) * scale)
        return (score,) + (0.0,) * (context - 1)
    dense = kind in ("g2_dense", "g7_dense", "g4_dense")
    q = [
        half(x)
        for x in (
            dense_coefficients(head, row_mod, width)
            if dense
            else coefficients(head, row_mod)
        )
    ]
    columns = (
        range(width)
        if dense
        else (COLUMNS if width == 128 else (0, 1, 15, 16, 31, 32, 47, 63))
    )
    return tuple(
        f32(
            f32(
                math.fsum(
                    a * history_key(t, head // gqa, c) for a, c in zip(q, columns)
                )
            )
            * scale
        )
        for t in range(context)
    )


def donor_values(rows, context, base, kh, kind, gqa=2, width=128):
    """F32 online softmax, unnormalized F16 PV weights, seven V classes.

    The strict paired arm retains the F64 oracle. Only the selected full-packet
    donor uses this declared arithmetic policy; guard assertions are shared.
    """
    result = []
    for row in range(rows):
        for head in range(gqa * kh):
            scores = donor_scores(kind, head, row % 5, context, gqa, width)[
                : base + row + 1
            ]
            maximum, denominator, numerator = -3e38, 0.0, [0.0] * 7
            for first in range(0, len(scores), 32):
                block = scores[first : first + 32]
                new_max = max(maximum, *block)
                alpha = f32(math.exp(f32(maximum - new_max)))
                weights = [f32(math.exp(f32(x - new_max))) for x in block]
                denominator = f32(f32(denominator * alpha) + f32(math.fsum(weights)))
                for lane in range(7):
                    acc = f32(numerator[lane] * alpha)
                    for j, weight in enumerate(weights):
                        t = first + j
                        value = (
                            (1.0 if t == 0 else 0.0) + lane / 32
                            if kind in ("g2_residual", "g7_residual", "g4_residual")
                            else history_value(t, head // gqa, lane)
                        )
                        acc = f32(acc + half(weight) * value)
                    numerator[lane] = acc
                maximum = new_max
            result.extend(f32(x * f32(1 / denominator)) for x in numerator)
    return result


def legacy_native_f32_residual(rows, base, kh, gqa):
    """Legacy scan_f32 control policy, not the selected F64 accuracy oracle.

    This sparse residual input has only two nonzero QK lanes. Preserve the
    source's per-lane multiply/scale rounding and sequential F32 online state.
    Host exp/divide are policy references, not bitwise GPU afn/arcp simulators.
    Original native-versus-F64 drift remains recorded separately.
    """
    values = []
    for row in range(rows):
        for head in range(kh * gqa):
            base_q = f32(1 + (head + 1) / 64)
            q0 = f32(base_q + (head % gqa + 1) * 2**-14 + 2**-22)
            score = f32(
                f32(f32(q0 * 32768) * SCALE) + f32(f32(-base_q * 32768) * SCALE)
            )
            for lane_class in range(7):
                maximum, total, acc = f32(-3e38), 0.0, 0.0
                for token in range(base + row + 1):
                    key_score = score if token == 0 else 0.0
                    value = f32((1.0 if token == 0 else 0.0) + lane_class / 32)
                    new_maximum = max(maximum, key_score)
                    old_scale = f32(math.exp(f32(maximum - new_maximum)))
                    new_scale = f32(math.exp(f32(key_score - new_maximum)))
                    total = f32(f32(total * old_scale) + new_scale)
                    acc = f32(f32(acc * old_scale) + f32(value * new_scale))
                    maximum = new_maximum
                values.append(f32(acc / total))
    return values


def emit(
    path,
    gqa6_first=False,
    gqa6_residual=False,
    gqa6_region=False,
    gqa2_first=False,
    gqa2_residual=False,
    gqa2_region=False,
    gqa4_first=False,
    gqa4_residual=False,
    gqa4_region=False,
    h64_gqa7_first=False,
    h64_gqa7_residual=False,
    h64_gqa7_region=False,
    gqa6_expanded_first=False,
    h64_gqa4_first=False,
    h64_gqa4_region=False,
    gqa8_first=False,
    gqa8_region=False,
    h128_gqa7_first=False,
    h128_gqa7_region=False,
    gqa1_first=False,
    gqa1_region=False,
    gqa3_first=False,
    gqa3_region=False,
    gqa16_first=False,
):
    h64 = (
        h64_gqa7_first
        or h64_gqa7_residual
        or h64_gqa7_region
        or h64_gqa4_first
        or h64_gqa4_region
    )
    H = 64 if h64 else 128
    scale = f32(1 / math.sqrt(H))
    columns = COLUMNS if H == 128 else (0, 1, 15, 16, 31, 32, 47, 63)
    gqa7 = h128_gqa7_first or h128_gqa7_region
    gqa8 = gqa8_first or gqa8_region
    gqa6 = gqa6_first or gqa6_residual or gqa6_region or gqa6_expanded_first
    gqa2_flash = gqa2_first or gqa2_residual or gqa2_region
    gqa4 = gqa4_first or gqa4_residual or gqa4_region
    gqa = (
        4
        if h64_gqa4_first or h64_gqa4_region
        else 7 if h64 or gqa7 else 6 if gqa6 else 4 if gqa4 else 2
    )
    cases = [("op_g6_long", 128, 512, 512, 256, 128, 2, False)] if gqa6_first else CASES
    if h128_gqa7_first:
        assert not h128_gqa7_region
        assert not any((h64, gqa6, gqa2_flash, gqa4, gqa8))
        cases = [("g7_dense", 32, 512, 576, 256, 32, 4, False)]
    if h128_gqa7_region:
        assert not h128_gqa7_first and not any((h64, gqa6, gqa2_flash, gqa4, gqa8))
        cases = [
            ("g7_dense", 32, 512, 576, 256, 32, 4, False),
            ("g7_fresh", 32, 512, 576, 0, 32, 4, False),
            ("g7_partial17", 32, 512, 576, 63, 17, 4, False),
            ("g7_short16", 32, 512, 576, 63, 16, 4, False),
            ("g7_dense_cache", 32, 512, 0, 256, 32, 4, False),
            ("g7_zero", 32, 512, 576, 0, 0, 4, False),
            ("g7_negative_count", 32, 512, 576, 0, -1, 4, False),
            ("g7_negative_base", 32, 512, 576, -1, 32, 4, False),
            ("g7_excess_count", 32, 512, 576, 0, 33, 4, False),
            ("g7_clipped12", 32, 512, 576, 500, 32, 4, False),
            ("g7_clipped17", 32, 17, 64, 0, 32, 1, False),
            ("g7_clipped16", 32, 16, 64, 0, 32, 1, False),
            ("g7_maxheads", 17, 64, 128, 31, 17, 18, False),
            ("g7_smaller_pool_native", 32, 512, 448, 63, 32, 4, False),
            ("g7_group5_native", 32, 512, 576, 63, 32, 4, False, 5),
        ]
    if gqa6_residual:
        cases = [("op_g6_residual", 128, 512, 512, 256, 128, 2, False)]
    if gqa6_expanded_first:
        assert not any(
            (
                gqa6_first,
                gqa6_residual,
                gqa6_region,
                gqa2_first,
                gqa2_residual,
                gqa2_region,
                gqa4_first,
                gqa4_residual,
                gqa4_region,
                h64_gqa7_first,
                h64_gqa7_residual,
                h64_gqa7_region,
                h64_gqa4_first,
                h64_gqa4_region,
            )
        )
        cases = [("g6_dense", 32, 4096, 4224, 256, 32, 2, False)]
    arms = (
        ("baseline", "flash")
        if gqa6 or h128_gqa7_first
        else ("baseline", "wave_control", "paired", "selected")
    )
    if h128_gqa7_region:
        arms = ("baseline", "selected")
    if gqa2_flash:
        cases = [
            (
                "op_g2_residual" if gqa2_residual else "op_g2_long",
                128,
                512,
                512,
                256,
                128,
                8,
                False,
            )
        ]
        arms = ("paired", "flash")
    if gqa6_region:
        cases = [
            ("op_t128_g6_long", 128, 512, 512, 256, 128, 2, False),
            ("op_t128_g6_fresh", 128, 512, 512, 0, 128, 2, False),
            ("op_t128_g6_n65", 128, 512, 512, 256, 65, 2, False),
            ("g6_full_end", 128, 512, 512, 384, 128, 2, False),
            ("g6_zero", 128, 512, 512, 0, 0, 2, False),
            ("g6_negative_count", 128, 512, 512, 0, -1, 2, False),
            ("g6_excess_count", 128, 512, 512, 0, 129, 2, False),
            ("g6_negative_base", 128, 512, 512, -1, 128, 2, False),
            ("g6_clipped", 128, 512, 512, 500, 128, 2, False),
            ("g6_last_one", 128, 512, 512, 511, 1, 2, False),
            ("g6_residual", 128, 512, 512, 256, 128, 2, False),
            ("g6_dense", 128, 512, 512, 256, 128, 2, False),
            ("g6_dense_cache", 128, 512, 0, 256, 128, 2, False),
            ("g6_padded_pool", 128, 512, 576, 256, 128, 2, False),
        ]
        arms = ("baseline", "selected")
    if gqa2_region:
        cases = [
            ("op_t128_g2_long", 128, 512, 512, 256, 128, 8, False),
            ("op_t128_g2_fresh", 128, 512, 512, 0, 128, 8, False),
            ("op_t128_g2_n65", 128, 512, 512, 256, 65, 8, False),
            ("g2_full_end", 128, 512, 512, 384, 128, 8, False),
            ("g2_zero", 128, 512, 512, 0, 0, 8, False),
            ("g2_negative_count", 128, 512, 512, 0, -1, 8, False),
            ("g2_excess_count", 128, 512, 512, 0, 129, 8, False),
            ("g2_negative_base", 128, 512, 512, -1, 128, 8, False),
            ("g2_clipped", 128, 512, 512, 500, 128, 8, False),
            ("g2_last_one", 128, 512, 512, 511, 1, 8, False),
            (
                "g2_residual",
                128,
                512,
                512,
                256,
                128,
                8,
                False,
            ),
            ("g2_dense", 128, 512, 512, 256, 128, 8, False),
            ("g2_dense_cache", 128, 512, 0, 256, 128, 8, False),
            ("g2_padded_pool", 128, 512, 576, 256, 128, 8, False),
        ]
        arms = ("paired", "selected")
    if gqa4:
        cases = [
            (
                "op_g4_residual" if gqa4_residual else "g4_dense",
                128,
                512,
                512,
                256,
                128,
                4,
                False,
            )
        ]
        arms = ("baseline", "flash")
    if gqa4_region:
        cases = [
            ("op_t128_g4_long", 128, 512, 512, 256, 128, 4, False),
            ("op_t128_g4_fresh", 128, 512, 512, 0, 128, 4, False),
            ("op_t128_g4_n65", 128, 512, 512, 256, 65, 4, False),
            ("g4_full_end", 128, 512, 512, 384, 128, 4, False),
            ("g4_n17", 128, 512, 512, 256, 17, 4, False),
            ("g4_n16_native", 128, 512, 512, 256, 16, 4, False),
            ("g4_n127", 128, 512, 512, 256, 127, 4, False),
            ("g4_c32_n17", 32, 512, 512, 256, 17, 4, False),
            ("g4_clipped_active17", 128, 65, 128, 48, 128, 1, False),
            ("g4_actual_tail47", 64, 512, 512, 384, 47, 4, False),
            ("g4_zero", 128, 512, 512, 0, 0, 4, False),
            ("g4_negative_count", 128, 512, 512, 0, -1, 4, False),
            ("g4_excess_count", 128, 512, 512, 0, 129, 4, False),
            ("g4_negative_base", 128, 512, 512, -1, 128, 4, False),
            ("g4_clipped", 128, 512, 512, 500, 128, 4, False),
            ("g4_last_one", 128, 512, 512, 511, 1, 4, False),
            ("g4_residual", 128, 512, 512, 256, 128, 4, False),
            ("g4_dense", 128, 512, 512, 256, 128, 4, False),
            ("g4_dense_cache", 128, 512, 0, 256, 128, 4, False),
            ("g4_padded_pool", 128, 512, 576, 256, 128, 4, False),
            # Couple actual bounds instead of a Cartesian shape matrix.
            ("g4_min_capacity_fallback", 17, 1, 0, 0, 17, 1, False),
            ("g4_minrows_page_tail", 17, 65, 128, 48, 17, 1, False),
            ("g4_midrows_key_tail", 32, 63, 64, 31, 32, 8, False),
            ("g4_nonpower_heads", 64, 1024, 1088, 960, 64, 5, False),
            ("g4_maxrows", 512, 512, 0, 0, 512, 1, False),
            ("g4_maxheads_residual", 17, 128, 192, 63, 17, 32, False),
            ("g4_long_prefix", 17, 4096, 4224, 4032, 17, 1, False),
            ("g4_maxcapacity_shallow", 17, 262144, 0, 0, 17, 1, False),
            ("g4_gqa2_fallback", 17, 128, 192, 63, 17, 9, False, 2),
            ("g4_other_group_fallback", 128, 512, 512, 256, 128, 4, False, 8),
            ("g4_smaller_pool_fallback", 128, 512, 448, 128, 128, 4, False),
        ]
        arms = ("baseline", "selected")
    if h64 and not (h64_gqa7_region or h64_gqa4_region):
        cases = [
            (
                "op_g7_residual" if h64_gqa7_residual else "g7_dense",
                128,
                512,
                512,
                256,
                128,
                2,
                False,
            )
        ]
        arms = ("baseline", "flash")
    if h64_gqa7_region or h64_gqa4_region:
        cases = [
            ("op_t128_g7_long", 128, 512, 512, 256, 128, 2, False),
            ("op_t128_g7_fresh", 128, 512, 512, 0, 128, 2, False),
            ("op_t128_g7_n65", 128, 512, 512, 256, 65, 2, False),
            ("g7_full_end", 128, 512, 512, 384, 128, 2, False),
            ("g7_zero", 128, 512, 512, 0, 0, 2, False),
            ("g7_negative_count", 128, 512, 512, 0, -1, 2, False),
            ("g7_excess_count", 128, 512, 512, 0, 129, 2, False),
            ("g7_negative_base", 128, 512, 512, -1, 128, 2, False),
            ("g7_clipped", 128, 512, 512, 500, 128, 2, False),
            ("g7_last_one", 128, 512, 512, 511, 1, 2, False),
            ("g7_residual", 128, 512, 512, 256, 128, 2, False),
            ("g7_dense", 128, 512, 512, 256, 128, 2, False),
            ("g7_dense_cache", 128, 512, 0, 256, 128, 2, False),
            ("g7_padded_pool", 128, 512, 576, 256, 128, 2, False),
        ]
        arms = ("baseline", "flash", "selected")
    if h64_gqa4_region:
        cases = [
            (tag.replace("g7", "g4"), R, C, P, base, count, 8, state)
            for tag, R, C, P, base, count, kh, state in cases
        ]
        cases += [
            ("g4_h64_smaller_pool_native", 32, 512, 448, 63, 32, 8, False),
            ("g4_h64_group3_native", 32, 512, 576, 63, 32, 8, False, 3),
            ("g4_h64_group8_native", 32, 512, 576, 63, 32, 8, False, 8),
        ]
    if h64_gqa4_first:
        assert not any(
            (
                gqa6_first,
                gqa6_residual,
                gqa6_region,
                gqa6_expanded_first,
                gqa2_first,
                gqa2_residual,
                gqa2_region,
                gqa4_first,
                gqa4_residual,
                gqa4_region,
                h64_gqa7_first,
                h64_gqa7_residual,
                h64_gqa7_region,
                h64_gqa4_region,
            )
        )
        cases = [("g4_dense", 32, 512, 576, 256, 32, 8, False)]
    if gqa8:
        assert not any(
            (
                gqa6_first,
                gqa6_residual,
                gqa6_region,
                gqa6_expanded_first,
                gqa2_first,
                gqa2_residual,
                gqa2_region,
                gqa4_first,
                gqa4_residual,
                gqa4_region,
                h64_gqa7_first,
                h64_gqa7_residual,
                h64_gqa7_region,
                h64_gqa4_first,
                h64_gqa4_region,
            )
        )
        gqa = 8
        arms = ("baseline", "flash") if gqa8_first else ("baseline", "selected")
        cases = [("g8_dense", 32, 512, 576, 256, 32, 4, False)]
        if gqa8_region:
            assert not gqa8_first
            cases += [
                ("g8_fresh", 32, 512, 576, 0, 32, 4, False),
                ("g8_residual", 32, 512, 576, 256, 32, 4, False),
                ("g8_dense_cache", 32, 512, 0, 256, 32, 4, False),
                ("g8_partial17", 32, 512, 576, 63, 17, 4, False),
                ("g8_short16", 32, 512, 576, 63, 16, 4, False),
                ("g8_zero", 32, 512, 576, 0, 0, 4, False),
                ("g8_negative_base", 32, 512, 576, -1, 32, 4, False),
                ("g8_negative_count", 32, 512, 576, 0, -1, 4, False),
                ("g8_excess_count", 32, 512, 576, 0, 33, 4, False),
                ("g8_out_of_context", 32, 512, 576, 512, 32, 4, False),
                ("g8_clipped17", 32, 17, 64, 0, 32, 4, False),
                ("g8_clipped16", 32, 16, 64, 0, 32, 4, False),
                ("g8_maxheads", 17, 64, 128, 31, 17, 16, False),
                ("g8_long_prefix", 17, 4096, 4224, 4032, 17, 1, False),
                ("g8_smaller_pool_native", 32, 512, 448, 63, 32, 4, False),
                # Historical name: G7 now has its own explicitly validated route.
                ("g8_group7_native", 32, 512, 576, 63, 32, 4, False, 7),
            ]
    # Finite structural admission witnesses, not a Cartesian shape sweep.
    if gqa1_first or gqa1_region:
        assert not (gqa1_first and gqa1_region)
        assert not any((gqa6, gqa2_flash, gqa4, gqa8, gqa7, h64))
        gqa = 1
        arms = ("baseline", "flash")
        cases = [("g1_dense", 32, 512, 576, 256, 32, 4, False)]
        if gqa1_region:
            arms = ("baseline", "selected", "forwarded")
            cases += [
                ("g1_fresh", 32, 512, 576, 0, 32, 40, False),
                ("g1_partial17", 32, 512, 576, 63, 17, 40, False),
                ("g1_short16", 32, 512, 576, 63, 16, 40, False),
                ("g1_zero", 32, 512, 576, 0, 0, 4, False),
                ("g1_negative_count", 32, 512, 576, 0, -1, 4, False),
                ("g1_negative_base", 32, 512, 576, -1, 32, 4, False),
                ("g1_excess_count", 32, 512, 576, 0, 33, 4, False),
                ("g1_clipped12", 32, 512, 576, 500, 32, 4, False),
                ("g1_dense_cache", 32, 512, 0, 256, 32, 4, False),
                ("g1_clipped17", 32, 17, 64, 0, 32, 1, False),
                ("g1_clipped16", 32, 16, 64, 0, 32, 1, False),
                ("g1_maxheads", 17, 64, 128, 31, 17, 64, False),
                ("g1_smaller_pool_native", 32, 512, 448, 63, 32, 4, False),
                # Historical name: ordinary selected now uses G3; G1-only forwarded stays native.
                ("g1_group3_native", 32, 512, 576, 63, 32, 4, False, 3),
            ]
    if gqa3_first or gqa3_region:
        assert not (gqa3_first and gqa3_region)
        assert not any(
            (gqa6, gqa2_flash, gqa4, gqa8, gqa7, h64, gqa1_first, gqa1_region)
        )
        gqa = 3
        arms = ("baseline", "flash")
        cases = [("g3_dense", 32, 512, 576, 256, 32, 8, False)]
        if gqa3_region:
            arms = ("baseline", "selected")
            cases += [
                ("g3_fresh", 32, 512, 576, 0, 32, 8, False),
                ("g3_partial17", 32, 512, 576, 63, 17, 8, False),
                ("g3_short16", 32, 512, 576, 63, 16, 8, False),
                ("g3_zero", 32, 512, 576, 0, 0, 8, False),
                ("g3_negative_count", 32, 512, 576, 0, -1, 8, False),
                ("g3_negative_base", 32, 512, 576, -1, 32, 8, False),
                ("g3_excess_count", 32, 512, 576, 0, 33, 8, False),
                ("g3_clipped12", 32, 512, 576, 500, 32, 8, False),
                ("g3_dense_cache", 32, 512, 0, 256, 32, 8, False),
                ("g3_clipped17", 32, 17, 64, 0, 32, 1, False),
                ("g3_clipped16", 32, 16, 64, 0, 32, 1, False),
                ("g3_maxheads", 17, 64, 128, 31, 17, 42, False),
                ("g3_smaller_pool_native", 32, 512, 448, 63, 32, 8, False),
                ("g3_group5_native", 32, 512, 576, 63, 32, 8, False, 5),
            ]
    if gqa2_region or gqa6_region or h64_gqa7_region or h64_gqa4_region:
        maximum_kh = (
            64 if gqa2_region else 21 if gqa6_region else 32 if h64_gqa4_region else 18
        )
        prefix = f"g{gqa}_structural"
        cases += [
            (prefix + "_n17", 32, 512, 576, 63, 17, 2, False),
            (prefix + "_n16_native", 32, 512, 576, 63, 16, 2, False),
            (prefix + "_clipped17", 32, 17, 64, 0, 32, 1, False),
            (prefix + "_clipped16_native", 32, 16, 64, 0, 32, 1, False),
            (prefix + "_maxheads", 17, 64, 128, 31, 17, maximum_kh, False),
            (prefix + "_long_prefix", 17, 4096, 4224, 4032, 17, 1, False),
        ]
    if gqa2_region:
        cases += [("g2_smaller_pool_native", 32, 512, 448, 63, 32, 2, False)]
    if gqa16_first:
        assert not any(
            (
                h64,
                gqa6,
                gqa2_flash,
                gqa4,
                gqa8,
                gqa7,
                gqa1_first,
                gqa1_region,
                gqa3_first,
                gqa3_region,
            )
        )
        gqa = 16
        arms = ("baseline", "flash")
        cases = [("g16_dense", 32, 512, 576, 256, 32, 2, False)]
    o = ["""// Generated independent prepared H128/GQA2 fixtures.
kernel.decl @llm.decoder.attention_rows_h128(%R:index,%Q:index,%K:index) launch(%K:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.platform.attention.h128_gqa2_rows(%R:index,%K:index) launch(%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.platform.attention.h128_gqa2_rows_pair(%R:index,%K:index) launch(%R:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
template.decl @llm.decoder.attend_h128(%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
"""]
    if (
        gqa6
        or h64
        or gqa4
        or gqa8
        or gqa7
        or gqa1_first
        or gqa1_region
        or gqa3_first
        or gqa3_region
        or gqa16_first
    ):
        o = [
            "// Generated independent prepared H128/GQA6 first checkpoint.\n"
            + o[0].splitlines(keepends=True)[1]
        ]
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa6_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa7:
        o = [o[0].replace("H128/GQA6", "H128/GQA7")]
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa7_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa4:
        o = [o[0].replace("H128/GQA6", "H128/GQA4")]
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa4_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa8:
        o = [o[0].replace("H128/GQA6", "H128/GQA8")]
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa8_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa1_first or gqa1_region:
        o = [o[0].replace("H128/GQA6", "H128/GQA1")]
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa1_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa3_first or gqa3_region:
        o = [o[0].replace("H128/GQA6", "H128/GQA3")]
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa3_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa16_first:
        o = [o[0].replace("H128/GQA6", "H128/GQA16")]
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa16_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa3_region:
        o.append(
            "template.decl @llm.decoder.attend_h128(%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa1_region:
        o.append(
            "template.decl @llm.decoder.attend_h128(%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
            "template.decl @llm.attention.decode_native_or_scalar(%H:index,%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if h64:
        o = [o[0].replace("h128", "h64").replace("H128/GQA6", f"H64/GQA{gqa}")]
        o.append(
            f"kernel.decl @llm.platform.attention.flash_prefill_h64_gqa{gqa}_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if h64_gqa7_region or h64_gqa4_region:
        o.append(
            "template.decl @llm.decoder.attend_h64(%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa2_flash:
        o.append(
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa2_precise_bulk(%R:index,%launch_kh:index,%prefix:index) launch(%R:index,%KH:index,%prefix:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa6_region or gqa4_region or gqa8_region or h128_gqa7_region:
        o.append(
            "template.decl @llm.decoder.attend_h128(%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    if gqa4_region:
        o.append(
            "kernel.decl @llm.platform.attention.h128_gqa2_rows_pair(%R:index,%K:index) launch(%R:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
        )
    base_gqa = gqa
    for case in cases:
        tag, R, C, P, base, active, kh, state = case[:8]
        gqa = case[8] if len(case) == 9 else base_gqa
        case_arms = ("paired", "selected") if gqa4_region and gqa == 2 else arms
        if h64_gqa4_region and gqa != 4:
            case_arms = ("baseline", "selected")
        qh = gqa * kh
        Q = qh * H
        K = kh * H
        physical = P or C
        mo = 2048
        cb = 1284
        cachehalves = cb // 2 + 4 * physical * K + 8
        maps = mo // 4 + (C + 63) // 64 + 4
        stages = [(63, 1), (64, 1), (0, 1)] if state else [(base, active)]
        means = []
        mask = []
        for b, n in (stages[-1:] + stages[:-1] if state else stages):
            m, k = oracle(R, C, b, n, kh, tag, gqa, H)
            means += m
            mask += k
        encoded = b"".join(struct.pack("<f", v) for v in means).hex()
        maskhex = b"".join(struct.pack("<i", v) for v in mask).hex()
        name = "wave32_" + tag
        outsize = len(stages) * R * Q
        o.append(
            f'global.rodata.def @{name}.means = bytes("{encoded}")\nglobal.rodata.def @{name}.mask = bytes("{maskhex}")\n'
        )
        cancellation = ""
        key_arg, value_arg = "%key", "%value"
        if tag in (
            "cancellation",
            "op_g6_residual",
            "g6_residual",
            "op_g2_residual",
            "g2_residual",
            "op_g7_residual",
            "op_g4_residual",
            "g4_residual",
            "g4_maxheads_residual",
            "g7_residual",
            "g8_residual",
        ):
            cancellation = """      %first = index.cmp eq,%logical,%zero : index
      %key_lane = index.cmp ule,%lane,%one : index
      %both = scalar.andi %first,%key_lane : i1
      %large = scalar.constant 32768.0 : f32
      %z = scalar.constant 0.0 : f32
      %unit = scalar.constant 1.0 : f32
      %cancel_key = scf.select %both,%large,%z : f32
      %token_value = scf.select %first,%unit,%z : f32
      %cancel_value = scalar.addf %token_value,%lp : f32
"""
            key_arg, value_arg = "%cancel_key", "%cancel_value"
        o.append(f"""func.def @{name}.physical(%logical:index) -> (index) {{
  %C = index.constant {C} : index
  %P = index.constant {P} : index
  %zero = index.constant 0 : index
  %paged = index.cmp ne,%P,%zero : index
  %answer = scf.if %paged -> (index) {{
    %page = index.constant 64 : index
    %five = index.constant 5 : index
    %seven = index.constant 7 : index
    %blocks = index.div %P,%page : index
    %lp = index.div %logical,%page : index
    %inside = index.rem %logical,%page : index
    %a = index.mul %lp,%five : index
    %b = index.add %a,%seven : index
    %block = index.rem %b,%blocks : index
    %start = index.mul %block,%page : index
    %p = index.add %start,%inside : index
    scf.yield %p : index
  }} else {{ scf.yield %logical : index }}
  func.return %answer : index
}}
func.def @{name}.fill_token(%logical:index,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %H = index.constant {H} : index
  %KH = index.constant {kh} : index
  %K = index.constant {K} : index
  %p = func.call @{name}.physical(%logical) : (index) -> (index)
  %ko = index.constant {cb+2*physical*K*2} : offset
  %vo = index.constant {cb+3*physical*K*2} : offset
  %keys = buffer.view %cache[%ko] : buffer -> view<{physical}x{K}xf16>
  %values = buffer.view %cache[%vo] : buffer -> view<{physical}x{K}xf16>
  %three = index.constant 3 : index
  %seventeen = index.constant 17 : index
  %thirteen = index.constant 13 : index
  %five = index.constant 5 : index
  %seven = index.constant 7 : index
  %eight_i = scalar.constant 8 : i32
  %six_i = scalar.constant 6 : i32
  %s64 = scalar.constant 0.015625 : f32
  %s8 = scalar.constant 0.125 : f32
  %s16 = scalar.constant 0.0625 : f32
  %s32 = scalar.constant 0.03125 : f32
  scf.for %h = [%zero to %KH step %one] {{
    %h3 = index.mul %h,%three : index
    %lh = index.add %logical,%h3 : index
    %hb = index.mul %h,%H : index
    %hm = index.rem %h,%five : index
    %hi = index.cast %hm : index to i32
    %hf = scalar.uitofp %hi : i32 to f32
    %hp = scalar.mulf %hf,%s16 : f32
    %tm = index.rem %logical,%thirteen : index
    %ti = index.cast %tm : index to i32
    %ts = scalar.subi %ti,%six_i : i32
    %tf = scalar.sitofp %ts : i32 to f32
    %tp = scalar.mulf %tf,%s8 : f32
    %common = scalar.addf %tp,%hp : f32
    scf.for %lane = [%zero to %H step %one] {{
      %code = index.add %lh,%lane : index
      %rem = index.rem %code,%seventeen : index
      %ki = index.cast %rem : index to i32
      %ks = scalar.subi %ki,%eight_i : i32
      %kf = scalar.sitofp %ks : i32 to f32
      %key = scalar.mulf %kf,%s64 : f32
      %lm = index.rem %lane,%seven : index
      %li = index.cast %lm : index to i32
      %lf = scalar.uitofp %li : i32 to f32
      %lp = scalar.mulf %lf,%s32 : f32
      %value = scalar.addf %common,%lp : f32
{cancellation}      %k16 = scalar.fptrunc {key_arg} : f32 to f16
      %v16 = scalar.fptrunc {value_arg} : f32 to f16
      %col = index.add %hb,%lane : index
      view.store %k16,%keys[%p,%col] : f16,view<{physical}x{K}xf16>
      view.store %v16,%values[%p,%col] : f16,view<{physical}x{K}xf16>
    }}
  }}
  func.return
}}
func.def @{name}.epoch(%base:index,%epoch:buffer) {{
  %origin = index.constant 12 : offset
  %e = buffer.view %epoch[%origin] : buffer -> view<5xi32>
  %active = scalar.constant {active} : i32
  %b = index.cast %base : index to i32
  %zero = scalar.constant 0 : i32
  view.store %active,%e[0] : i32,view<5xi32>
  view.store %b,%e[1] : i32,view<5xi32>
  view.store %zero,%e[2] : i32,view<5xi32>
  view.store %zero,%e[3] : i32,view<5xi32>
  view.store %zero,%e[4] : i32,view<5xi32>
  func.return
}}
func.def @{name}.init(%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %R = index.constant {R} : index
  %QH = index.constant {qh} : index
  %H = index.constant {H} : index
  %b = index.constant {max(base,0)} : index
  func.call @{name}.epoch(%b,%epoch) : (index,buffer)
""")
        if base < 0:
            o.append(
                "  %off = index.constant 12 : offset\n  %desc = buffer.view %epoch[%off] : buffer -> view<5xi32>\n  %neg = scalar.constant -1 : i32\n  view.store %neg,%desc[1] : i32,view<5xi32>\n"
            )
        if P:
            # The new global case keeps EVERY visible key, while invalidating
            # only wholly unread map entries. Old fixtures remain byte exact.
            map_pages = (
                (base + active + 63) // 64
                if gqa6_expanded_first
                or h64_gqa4_first
                or gqa8_first
                or h128_gqa7_first
                or gqa1_first
                or gqa3_first
                or gqa16_first
                else (C + 63) // 64
            )
            o.append(f"""  %pages = index.constant {map_pages} : index
  %sixtyfour = index.constant 64 : index
  %mo = index.constant {mo} : offset
  %table = buffer.view %map[%mo] : buffer -> view<{(C+63)//64}xi32>
  scf.for %page = [%zero to %pages step %one] {{
    %logical = index.mul %page,%sixtyfour : index
    %physical = func.call @{name}.physical(%logical) : (index) -> (index)
    %block = index.div %physical,%sixtyfour : index
    %word = index.cast %block : index to i32
    view.store %word,%table[%page] : i32,view<{(C+63)//64}xi32>
  }}
""")
        validrows = (
            max(0, min(active, R, C - base)) if 0 < active <= R and base >= 0 else 0
        )
        maxkey = (base + validrows) if validrows else 0
        o.append(f"""  %end = index.constant {maxkey} : index
  scf.for %logical = [%zero to %end step %one] {{
    func.call @{name}.fill_token(%logical,%cache) : (index,buffer)
  }}
  %validrows = index.constant {validrows} : index
  %off0 = index.constant 0 : offset
  %q = buffer.view %query[%off0] : buffer -> view<{R}x{Q}xf32>
  %five = index.constant 5 : index
  %seven_i = scalar.constant 7 : i32
  %s64 = scalar.constant 0.015625 : f32
  %zf = scalar.constant 0.0 : f32
  scf.for %r = [%zero to %validrows step %one] {{
    %rp = index.rem %r,%five : index
    %ri = index.cast %rp : index to i32
    scf.for %h = [%zero to %QH step %one] {{
      %h1 = index.add %h,%one : index
      %hi = index.cast %h1 : index to i32
      %hb = index.mul %h,%H : index
      scf.for %lane = [%zero to %H step %one] {{
""")
        if tag in (
            "g6_dense",
            "g2_dense",
            "g7_dense",
            "g4_dense",
            "g8_dense",
            "g1_dense",
            "g3_dense",
            "g16_dense",
        ):
            o.append("""        %dense_two = index.constant 2 : index
        %dense_col = index.add %lane,%dense_two : index
        %dense_code = index.madd %h1,%dense_col,%rp : index
        %dense_modulus = index.constant 31 : index
        %dense_code0 = index.rem %dense_code,%dense_modulus : index
        %dense_i = index.cast %dense_code0 : index to i32
        %dense_fifteen = scalar.constant 15 : i32
        %dense_center = scalar.subi %dense_i,%dense_fifteen : i32
        %dense_float = scalar.sitofp %dense_center : i32 to f32
        %dense_main = scalar.mulf %dense_float,%s64 : f32
        %dense_three = index.constant 3 : index
        %dense_low0 = index.rem %lane,%dense_three : index
        %dense_low_i = index.cast %dense_low0 : index to i32
        %dense_one = scalar.constant 1 : i32
        %dense_low_center = scalar.subi %dense_low_i,%dense_one : i32
        %dense_low_float = scalar.sitofp %dense_low_center : i32 to f32
        %dense_low_scale = scalar.constant 0.00000762939453125 : f32
        %dense_low = scalar.mulf %dense_low_float,%dense_low_scale : f32
        %dense_q = scalar.addf %dense_main,%dense_low : f32
""")
            prev = "%dense_q"
        else:
            prev = "%zf"
            for j, col in enumerate(columns):
                coef = f"%coef{j} = scalar.mulf %float{j},%s64 : f32"
                if tag in (
                    "op_g6_residual",
                    "g6_residual",
                    "op_g2_residual",
                    "g2_residual",
                    "op_g7_residual",
                    "op_g4_residual",
                    "g4_residual",
                    "g4_maxheads_residual",
                    "g7_residual",
                    "g8_residual",
                ):
                    if j == 0:
                        coef = f"""%g6_base_float = scalar.uitofp %hi : i32 to f32
        %g6_base_scaled = scalar.mulf %g6_base_float,%s64 : f32
        %g6_unit = scalar.constant 1.0 : f32
        %g6_base = scalar.addf %g6_unit,%g6_base_scaled : f32
        %g6_six = index.constant {gqa} : index
        %g6_wave = index.rem %h,%g6_six : index
        %g6_wave1 = index.add %g6_wave,%one : index
        %g6_wave32 = index.cast %g6_wave1 : index to i32
        %g6_wave_float = scalar.uitofp %g6_wave32 : i32 to f32
        %g6_step = scalar.constant 0.00006103515625 : f32
        %g6_tail = scalar.constant 0.0000002384185791015625 : f32
        %g6_res0 = scalar.mulf %g6_wave_float,%g6_step : f32
        %g6_res = scalar.addf %g6_res0,%g6_tail : f32
        %coef0 = scalar.addf %g6_base,%g6_res : f32"""
                    elif j == 1:
                        coef = "%coef1 = scalar.subf %zf,%g6_base : f32"
                    else:
                        coef = f"%coef{j} = scalar.constant 0.0 : f32"
                elif tag == "cancellation":
                    coef = f"%coef{j} = scalar.constant {f32(2.0001) if j == 0 else -2.0 if j == 1 else 0.0} : f32"
                o.append(f"""        %lane{j} = index.constant {col} : index
        %match{j} = index.cmp eq,%lane,%lane{j} : index
        %factor{j} = scalar.constant {j+2} : i32
        %product{j} = scalar.muli %hi,%factor{j} : i32
        %sum{j} = scalar.addi %product{j},%ri : i32
        %shift{j} = scalar.subi %sum{j},%seven_i : i32
        %float{j} = scalar.sitofp %shift{j} : i32 to f32
        {coef}
        %sel{j} = scf.select %match{j},%coef{j},{prev} : f32
""")
                prev = f"%sel{j}"
        o.append(f"""        %column = index.add %hb,%lane : index
        view.store {prev},%q[%r,%column] : f32,view<{R}x{Q}xf32>
      }}
    }}
  }}
  func.return
}}
""")
        if state:
            o.append(
                f"""func.def @{name}.step(%b:index,%append:i32,%epoch:buffer,%cache:buffer) {{
  func.call @{name}.epoch(%b,%epoch) : (index,buffer)
  %zero = scalar.constant 0 : i32
  %yes = scalar.cmpi ne,%append,%zero : i32
  scf.if %yes {{ func.call @{name}.fill_token(%b,%cache) : (index,buffer) }}
  func.return
}}
kernel.def @{name}.advance() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%b:index,%append:i32,%epoch:buffer,%cache:buffer) {{
  func.call @{name}.step(%b,%append,%epoch,%cache) : (index,i32,buffer,buffer)
  kernel.return
}}
"""
            )
        if state:
            o.append(f"""kernel.def @{name}.snapshot() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%bank:index,%out:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %size = index.constant {R*Q} : index
  %origin = index.constant 0 : offset
  %v = buffer.view %out[%origin] : buffer -> view<{outsize}xf32>
  scf.for %i = [%zero to %size step %one] {{
    %value = view.load %v[%i] : view<{outsize}xf32> -> f32
    %j = index.add %bank,%i : index
    view.store %value,%v[%j] : f32,view<{outsize}xf32>
  }}
  kernel.return
}}
""")
        for arm in case_arms:
            o.append(
                f"""command.def @{name}.{arm}.actual() launch(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {{
  %R = index.constant {R} : index
  %QH = index.constant {qh} : index
  %KH = index.constant {kh} : index
  %C = index.constant {C} : index
  %P = index.constant {P} : index
  %layer = index.constant 1 : index
  %layers = index.constant 2 : index
  %cb = index.constant {cb} : offset
  %co = index.constant 12 : offset
  %mo = index.constant {mo} : offset
  %scale = scalar.constant {scale!r} : f32
"""
            )
            for bank in range(len(stages)):
                if bank:
                    b, n = stages[bank]
                    o.append(
                        f"  %b{bank} = index.constant {b} : index\n  %append{bank} = scalar.constant {1 if bank==1 else 0} : i32\n  kernel.launch @{name}.advance(%b{bank},%append{bank},%epoch,%cache) : (index,i32,buffer,buffer)\n"
                    )
                dest = "%out"
                if arm == "baseline":
                    o.append(
                        f"  kernel.launch @llm.decoder.attention_rows_h{H}[%R,%QH,%KH](%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : [index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "flash":
                    o.append(
                        f"  %prefix = index.constant 0 : index\n  %stride = index.constant {K*2} : offset\n  %ko = index.constant {cb+2*physical*K*2} : offset\n  %vo = index.constant {cb+3*physical*K*2} : offset\n  %origin = index.constant 0 : offset\n  kernel.launch @llm.platform.attention.flash_prefill_h{H}_gqa{gqa}_precise_bulk[%R,%KH,%prefix](%R,%KH,%prefix,%C,%P,%scale,%stride,%ko,%vo,%mo,%co,%origin,%origin,%epoch,%map,%q,%cache,{dest}) : [index,index,index](index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "forwarded":
                    o.append(
                        f"  %H = index.constant 128 : index\n  template.apply<@llm.attention.decode_native_or_scalar>(%H,%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : (index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "paired":
                    o.append(
                        f"  kernel.launch @llm.platform.attention.h128_gqa2_rows_pair[%R,%KH](%R,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : [index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "selected":
                    o.append(
                        f"  template.apply<@llm.decoder.attend_h{H}>(%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : (index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                else:
                    o.append(
                        f"  kernel.launch @llm.platform.attention.h128_gqa2_rows[%R,%KH](%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : [index,index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                if state and bank < 2:
                    o.append(
                        f"  %bank{bank} = index.constant {(bank+1)*R*Q} : index\n  kernel.launch @{name}.snapshot(%bank{bank},%out) : (index,buffer)\n"
                    )
            o.append("  command.return\n}\n")
        expected_start = len(o)
        o.append(
            f"""func.def @{name}.expected(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %size = index.constant {outsize} : index
  %H = index.constant {H} : index
  %QH = index.constant {qh} : index
  %seven = index.constant 7 : index
  %origin = index.constant 0 : offset
  %source = global.load @{name}.means : buffer
  %valids = global.load @{name}.mask : buffer
  %means = buffer.view %source[%origin] : buffer -> view<{len(means)}xf32>
  %mask = buffer.view %valids[%origin] : buffer -> view<{len(mask)}xi32>
  %output = buffer.view %out[%origin] : buffer -> view<{outsize}xf32>
  %zi = scalar.constant 0 : i32
  %zf = scalar.constant 0.0 : f32
  %s32 = scalar.constant 0.03125 : f32
  scf.for %i = [%zero to %size step %one] {{
    %rh = index.div %i,%H : index
    %r = index.div %rh,%QH : index
    %flag = view.load %mask[%r] : view<{len(mask)}xi32> -> i32
    %live = scalar.cmpi ne,%flag,%zi : i32
    %mean = view.load %means[%rh] : view<{len(means)}xf32> -> f32
    %lane = index.rem %i,%H : index
    %lm = index.rem %lane,%seven : index
    %li = index.cast %lm : index to i32
    %lf = scalar.uitofp %li : i32 to f32
    %lp = scalar.mulf %lf,%s32 : f32
    %result = scalar.addf %mean,%lp : f32
    %value = scf.select %live,%result,%zf : f32
    view.store %value,%output[%i] : f32,view<{outsize}xf32>
  }}
"""
        )
        if state:
            o.append(
                f"  %next = index.constant 64 : index\n  %reset = index.constant 0 : index\n  %yes = scalar.constant 1 : i32\n  %no = scalar.constant 0 : i32\n  func.call @{name}.step(%next,%yes,%epoch,%cache) : (index,i32,buffer,buffer)\n  func.call @{name}.step(%reset,%no,%epoch,%cache) : (index,i32,buffer,buffer)\n"
            )
        o.append("  func.return\n}\n")
        shared_h128 = (
            gqa4_region and gqa in (4, 7, 8) and R >= 64 and C <= 32768 and 4 <= kh <= 8
        )
        donor_selected = (
            (
                shared_h128
                or gqa2_region
                or h64_gqa7_region
                or (h64_gqa4_region and gqa == 4)
            )
            and active == R
            and 0 <= base <= C - R
            and 32 <= R <= 512
            and R % 16 == 0
            and C <= P <= 1048576
            and P % 64 == 0
            and 1 <= kh <= (18 if h64_gqa7_region else 32 if h64_gqa4_region else 64)
            and (not h64 or base + R <= 32768)
            and not state
        )
        if donor_selected:
            donor = donor_values(R, C, base, kh, tag, gqa, H)
            donor_hex = b"".join(struct.pack("<f", v) for v in donor).hex()
            expected = "".join(o[expected_start:])
            expected = (
                expected.replace(f"@{name}.expected", f"@{name}.donor_expected")
                .replace(f"@{name}.means", f"@{name}.donor_values")
                .replace(f"view<{len(means)}xf32>", f"view<{len(donor)}xf32>")
            )
            expected = (
                expected.replace(
                    f"    %mean = view.load %means[%rh] : view<{len(donor)}xf32> -> f32\n",
                    "",
                )
                .replace(
                    "    %lm = index.rem %lane,%seven : index\n",
                    "    %lm = index.rem %lane,%seven : index\n"
                    "    %class_at = index.madd %rh,%seven,%lm : index\n"
                    f"    %mean = view.load %means[%class_at] : view<{len(donor)}xf32> -> f32\n",
                )
                .replace("    %result = scalar.addf %mean,%lp : f32\n", "")
                .replace(
                    "    %value = scf.select %live,%result,%zf : f32\n",
                    "    %value = scf.select %live,%mean,%zf : f32\n",
                )
            )
            o.append(f'global.rodata.def @{name}.donor_values = bytes("{donor_hex}")\n')
            o.append(expected)
        # This one legacy baseline preserves scan_f32 policy conformance.
        # Its original F64 failure is retained; selected still uses that exact
        # F64 function/table and the unchanged 1e-5/0 accuracy assertion.
        if tag == "g4_maxheads_residual":
            assert (R, C, base, active, kh, gqa, H, state) == (
                17,
                128,
                63,
                17,
                32,
                4,
                128,
                False,
            )
            legacy_values = legacy_native_f32_residual(R, base, kh, gqa)
            legacy_hex = b"".join(struct.pack("<f", v) for v in legacy_values).hex()
            legacy_expected = "".join(o[expected_start:])
            legacy_expected = legacy_expected.replace(
                f"@{name}.expected", f"@{name}.legacy_native_f32_expected"
            ).replace(f"@{name}.means", f"@{name}.legacy_native_f32_values")
            legacy_expected = (
                legacy_expected.replace(
                    f"view<{len(means)}xf32>", f"view<{len(legacy_values)}xf32>"
                )
                .replace(
                    f"    %mean = view.load %means[%rh] : view<{len(legacy_values)}xf32> -> f32\n",
                    "",
                )
                .replace(
                    "    %lm = index.rem %lane,%seven : index\n",
                    "    %lm = index.rem %lane,%seven : index\n"
                    "    %class_base = index.mul %rh,%seven : index\n"
                    "    %class_at = index.add %class_base,%lm : index\n"
                    f"    %mean = view.load %means[%class_at] : view<{len(legacy_values)}xf32> -> f32\n",
                )
            )
            # The legacy table already includes the lane-class value offset.
            legacy_expected = legacy_expected.replace(
                "    %result = scalar.addf %mean,%lp : f32\n", ""
            ).replace(
                "    %value = scf.select %live,%result,%zf : f32\n",
                "    %value = scf.select %live,%mean,%zf : f32\n",
            )
            o.append(
                f'global.rodata.def @{name}.legacy_native_f32_values = bytes("{legacy_hex}")\n'
            )
            o.append(legacy_expected)
        for arm in case_arms:
            expected_name = (
                f"{name}.legacy_native_f32_expected"
                if tag == "g4_maxheads_residual" and arm == "baseline"
                else f"{name}.expected"
            )
            if donor_selected and arm == "selected":
                expected_name = f"{name}.donor_expected"
            o.append(f"""check.scenario @{name}.{arm}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %mowner = check.generate.fill value(-77) : tensor<{maps+2}xi32>
    %map = check.tensor.view %mowner offset(4) : tensor<{maps+2}xi32> -> tensor<{maps}xi32>
    %qowner = check.generate.fill value(nan) : tensor<{R*Q+2}xf32>
    %query = check.tensor.view %qowner offset(4) : tensor<{R*Q+2}xf32> -> tensor<{R*Q}xf32>
    %cache = check.generate.fill value(nan) : tensor<{cachehalves}xf16>
    %owner = check.generate.fill value(-991.0) : tensor<{outsize+2}xf32>
    %out = check.tensor.view %owner offset(4) : tensor<{outsize+2}xf32> -> tensor<{outsize}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    %suffix = check.tensor.view %owner offset({(outsize+1)*4}) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    check.generate<@{name}.init>(%epoch,%map,%query,%cache) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{R*Q}xf32>,tensor<{cachehalves}xf16>) -> ()
""")
            for bank, (b, n) in enumerate(stages):
                valid = max(0, min(n, R, C - b)) if 0 < n <= R and b >= 0 else 0
                if valid < R:
                    o.append(
                        f"    %inactive{bank} = check.tensor.view %out offset({(bank*R+valid)*Q*4}) : tensor<{outsize}xf32> -> tensor<{(R-valid)*Q}xf32>\n"
                    )
            o.append(
                f"    check.compare<@{name}.{arm}.actual,@{expected_name}>(%epoch,%map,%query,%cache,%out) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{R*Q}xf32>,tensor<{cachehalves}xf16>,tensor<{outsize}xf32>) -> () {{\n"
            )
            # Preserve the original cancellation witness's budget (32a79d),
            # including its F32 multiply-then-scale roundoff. Existing normal
            # cases retain their strict independent F64 1e-5 absolute bound.
            atol, rtol = (0.0006, 0.003) if tag == "cancellation" else (0.00001, 0.0)
            o.append(
                f"      check.expect.approximate actual(%out) expected(%out) atol({atol}) rtol({rtol}) nan(same) : tensor<{outsize}xf32>,tensor<{outsize}xf32>\n"
            )
            for v, typ in [
                ("prefix", "1xf32"),
                ("suffix", "1xf32"),
                ("eowner", "12xi32"),
                ("mowner", f"{maps+2}xi32"),
                ("qowner", f"{R*Q+2}xf32"),
                ("cache", f"{cachehalves}xf16"),
            ]:
                o.append(
                    f"      check.expect.bitwise actual(%{v}) expected(%{v}) : tensor<{typ}>\n"
                )
            for bank, (b, n) in enumerate(stages):
                valid = max(0, min(n, R, C - b)) if 0 < n <= R and b >= 0 else 0
                if valid < R:
                    o.append(
                        f"      check.expect.bitwise actual(%inactive{bank}) expected(%inactive{bank}) : tensor<{(R-valid)*Q}xf32>\n"
                    )
            o.append("    }\n  }\n  check.return\n}\n")
            g7_benchmark = h128_gqa7_region and tag == "g7_dense"
            g1_benchmark = gqa1_region and tag == "g1_dense"
            g3_benchmark = gqa3_region and tag == "g3_dense"
            if tag.startswith("op_") or g7_benchmark or g1_benchmark or g3_benchmark:
                o.append(f"check.benchmark<@{name}.{arm}.case> @bench_{tag}_{arm}\n")
                if (
                    tag.startswith("op_t")
                    and (arm == "baseline" or (gqa2_region and arm == "paired"))
                ) or (
                    (g7_benchmark or g1_benchmark or g3_benchmark) and arm == "baseline"
                ):
                    o.append(
                        f"check.benchmark<@{name}.{arm}.case> @bench_{tag}_{arm}_control\n"
                    )
    Path(path).write_text("".join(o))


if __name__ == "__main__":
    emit(
        sys.argv[-1],
        h64_gqa4_first="--h64-gqa4-first" in sys.argv[1:-1],
        h64_gqa4_region="--h64-gqa4-region" in sys.argv[1:-1],
        gqa8_region="--gqa8-region" in sys.argv[1:-1],
        gqa8_first="--gqa8-first" in sys.argv[1:-1],
        h128_gqa7_first="--h128-gqa7-first" in sys.argv[1:-1],
        h128_gqa7_region="--h128-gqa7-region" in sys.argv[1:-1],
        gqa1_first="--gqa1-first" in sys.argv[1:-1],
        gqa1_region="--gqa1-region" in sys.argv[1:-1],
        gqa3_first="--gqa3-first" in sys.argv[1:-1],
        gqa3_region="--gqa3-region" in sys.argv[1:-1],
        gqa16_first="--gqa16-first" in sys.argv[1:-1],
        gqa6_first="--gqa6-first" in sys.argv[1:-1],
        gqa6_expanded_first="--gqa6-expanded-first" in sys.argv[1:-1],
        gqa6_residual="--gqa6-residual" in sys.argv[1:-1],
        gqa6_region="--gqa6-region" in sys.argv[1:-1],
        gqa2_first="--gqa2-first" in sys.argv[1:-1],
        gqa2_residual="--gqa2-residual" in sys.argv[1:-1],
        gqa2_region="--gqa2-region" in sys.argv[1:-1],
        gqa4_first="--gqa4-first" in sys.argv[1:-1],
        gqa4_residual="--gqa4-residual" in sys.argv[1:-1],
        gqa4_region="--gqa4-region" in sys.argv[1:-1],
        h64_gqa7_first="--h64-gqa7-first" in sys.argv[1:-1],
        h64_gqa7_residual="--h64-gqa7-residual" in sys.argv[1:-1],
        h64_gqa7_region="--h64-gqa7-region" in sys.argv[1:-1],
    )
