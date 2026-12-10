#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
import math
import unittest

import fixtures


class OracleTest(unittest.TestCase):
    def test_half_nearest_even_ties(self):
        self.assertEqual(fixtures.half(0.500244140625), 0.5)
        self.assertEqual(fixtures.half(0.500732421875), 0.5009765625)
        values = [1.0, 3.0] * 320
        gamma = [0.5 + (c % 9) / 4096 for c in range(640)]
        expected = fixtures.rms_reference(values, gamma, 800.0, 0.0, True, True)
        self.assertEqual(
            expected, [fixtures.half(v / 2 * g) for v, g in zip(values, gamma)]
        )

    def test_divisor_epsilon_and_unweighted_are_distinct(self):
        values = [-3.0, 1.0, 2.0]
        weights = [0.5, 2.0, -1.0]
        a = fixtures.rms_reference(values, weights, 3.0, 0.25)
        b = fixtures.rms_reference(values, weights, 6.0, 0.25)
        c = fixtures.rms_reference(values, weights, 3.0, 0.25, False)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        for v, x in zip(c, values):
            self.assertAlmostEqual(v, x / math.sqrt(14 / 3 + 0.25), places=6)

    def test_cross_tile_lowest_id_and_negative_scores(self):
        values = [-9.0] * 8193
        values[4095] = values[4096] = values[8192] = -1.0
        self.assertEqual(fixtures.winner(values), (-1.0, 4095))
        self.assertEqual(fixtures.winner(values[4096:8192], 4096), (-1.0, 4096))
        self.assertEqual(fixtures.winner(values[8192:], 8192), (-1.0, 8192))
        self.assertEqual(fixtures.winner([-8.0] * 257), (-8.0, 0))


if __name__ == "__main__":
    unittest.main()
