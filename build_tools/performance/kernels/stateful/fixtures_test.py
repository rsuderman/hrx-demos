#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Cross-check the independent anchors before using them as GPU oracles."""

import math
import unittest

import fixtures


class StateOracleTest(unittest.TestCase):
    def test_closed_form_against_full_vector_delta_update(self):
        # A direct vector state update differs structurally from the fixture's
        # geometric sum. Check non-updated entries as well as selected readout.
        for head in [0, 15, 16, 31, 47, 63]:
            for column in [0, 1, 63, 127]:
                for count in [1, 3, 5]:
                    key = [float(k == head % 16) for k in range(128)]
                    state = [fixtures.initial(head, column, k) for k in range(128)]
                    for token in range(count):
                        decayed = [0.5 * v for v in state]
                        prediction = math.fsum(s * k for s, k in zip(decayed, key))
                        delta = (
                            fixtures.value_at(token, head, column) - prediction
                        ) / 2
                        state = [s + k * delta for s, k in zip(decayed, key)]
                    self.assertAlmostEqual(
                        state[head % 16],
                        fixtures.selected_state(count, head, column),
                        places=14,
                    )
                    for k, value in enumerate(state):
                        if k != head % 16:
                            self.assertEqual(
                                value, fixtures.initial(head, column, k) * 2.0**-count
                            )

    def test_conv4_uses_chronological_history_and_preserves_source(self):
        width = 6144
        size = width * 6 + 192
        history = [fixtures.POISON] * size
        history[64 : 64 + 3 * width] = [0.0] * (3 * width)
        history[64:67] = [1.0, 2.0, 4.0]
        inputs = [0.0] * (8 * width)
        for token, value in enumerate([8.0, 16.0, 32.0], 1):
            inputs[token * width] = value
        weights = [0.0] * (4 * width)
        weights[:4] = [1 / 16, 3 / 16, 5 / 16, 7 / 16]
        before = history.copy()
        output, _, after = fixtures.conv_oracle(
            inputs, weights, history, 3, width, True
        )
        self.assertEqual(output[width], fixtures.f32(fixtures.silu(83 / 16)))
        writer = 3 * width + 128
        self.assertEqual(after[writer : writer + 3], [8.0, 16.0, 32.0])
        self.assertEqual(after[:writer], before[:writer])
        self.assertEqual(history, before)
        _, _, unpublished = fixtures.conv_oracle(
            inputs, weights, history, 3, width, False
        )
        self.assertEqual(unpublished, before)


if __name__ == "__main__":
    unittest.main()
