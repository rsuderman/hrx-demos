# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Policy-sensitive independent anchors, not a second provider implementation."""

import math
import unittest

import fixtures as f


class OracleTest(unittest.TestCase):
    def test_half_reciprocal_product_differs_from_f32_division(self):
        query = [0.0] * 256
        keys = [[0.0] * 256 for _ in range(3)]
        values = [[5 / 16] * 256, [0.0] * 256, [0.0] * 256]
        result = f.half_attention(query, keys, values, [1.0] * 256)
        self.assertEqual(result[0], 0.1041259765625)
        prohibited = f.H((5 / 16) / 3)
        self.assertEqual(prohibited, 0.10418701171875)
        self.assertNotEqual(f.packed(result, "f"), f.packed([prohibited] * 256, "f"))
        self.assertAlmostEqual(
            f.logical_attention(query, keys, values, 1 / 16, [1.0] * 256)[0],
            5 / 48,
            places=8,
        )

    def test_normalize_rotate_keeps_nonrotary_tail(self):
        raw = [0.0] * 256
        raw[96] = 1.0
        at0 = f.normalize_rotate(raw, 0, 64, f.H256_STEP, [0.125] * 256)
        late = f.normalize_rotate(raw, 127, 64, f.H256_STEP, [0.125] * 256)
        self.assertEqual(at0, late)
        self.assertGreater(at0[96], 1.99)
        self.assertTrue(all(v == 0 for i, v in enumerate(late) if i != 96))

    def test_logical_attention_is_causal_and_head_specific(self):
        q = [1.0, 0.0]
        keys = [[0.0, 0.0], [1.0, 0.0]]
        values = [[0.0, 1.0], [1.0, 0.0]]
        one = f.logical_attention(q, keys[:1], values[:1], 1.0, [0.5, 0.25])
        two = f.logical_attention(q, keys, values, 1.0, [0.5, 0.25])
        self.assertEqual(one, [0.0, 0.25])
        self.assertAlmostEqual(two[0], 0.5 * math.e / (1 + math.e), places=7)
        self.assertAlmostEqual(two[1], 0.25 / (1 + math.e), places=7)


if __name__ == "__main__":
    unittest.main()
