# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Bounded storage checks for the large actual-model validation runner."""

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "epoch_validation", Path(__file__).with_name("run_epoch_validation.py")
)
epoch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(epoch)


class Lfm3LayoutTest(unittest.TestCase):
    def setUp(self):
        self.facts = {
            "loomify.model.hidden_size": 2048,
            "loomify.model.layer_count": 24,
            "loomify.model.attention_layer_count": 11,
            "loomify.model.kv_size": 512,
            "loomify.shortconv.taps": 7,
            "loomify.shortconv.history_base": 1536,
            "loomify.attention.cache_base": 640512,
            "loomify.attention.cache_capacity": 512,
            "loomify.attention.pool_capacity": 512,
        }

    def test_history_precedes_only_the_actual_attention_planes(self):
        # Thirteen six-slot convolution histories, then eleven K/V pairs.
        self.assertEqual(
            epoch.lfm3_state_layout(self.facts, 128, 512, 2048),
            (1536, 640512, 12174848, 22, 1024),
        )

    def test_inconsistent_emitted_extents_are_rejected(self):
        for field, value in (
            ("loomify.shortconv.taps", 6),
            ("loomify.model.attention_layer_count", 0),
            ("loomify.model.attention_layer_count", 24),
            ("loomify.model.layer_count", 65),
            ("loomify.model.kv_size", 0),
            ("loomify.shortconv.history_base", 0),
            ("loomify.attention.cache_base", 640516),
            ("loomify.attention.cache_capacity", 64),
            ("loomify.attention.pool_capacity", 576),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(AssertionError),
            ):
                epoch.lfm3_state_layout(
                    dict(self.facts, **{field: value}), 128, 512, 2048
                )

    def test_shifted_history_and_unreviewed_profiles_are_rejected(self):
        shifted = dict(self.facts)
        shifted["loomify.shortconv.history_base"] += 4
        shifted["loomify.attention.cache_base"] += 4
        with self.assertRaises(AssertionError):
            epoch.lfm3_state_layout(shifted, 128, 512, 2048)
        for tokens, context, hidden in (
            (8, 512, 2048),
            (128, 64, 2048),
            (128, 512, 1024),
        ):
            with self.subTest(tokens=tokens, context=context, hidden=hidden):
                with self.assertRaises(AssertionError):
                    epoch.lfm3_state_layout(self.facts, tokens, context, hidden)


class MappedStateTest(unittest.TestCase):
    def test_round_trip_unlink_and_chunk_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            length = 2 * epoch.MappedState.chunk + 19
            state = epoch.MappedState.create(root / "state.raw", length)
            self.assertEqual(state[-19:], bytes(19))
            state.data[epoch.MappedState.chunk - 2 : epoch.MappedState.chunk + 2] = (
                b"live"
            )
            expected = (
                bytes(epoch.MappedState.chunk - 2)
                + b"live"
                + bytes(length - epoch.MappedState.chunk - 2)
            )
            self.assertEqual(state, expected)
            self.assertEqual(state.digest(), hashlib.sha256(expected).hexdigest())
            state.save(root / "state.npy")
            captured = epoch.MappedState.load(root / "state.npy")
            (root / "state.npy").unlink()
            self.assertEqual(captured, state)
            self.assertEqual(captured[1:-1], expected[1:-1])
            state.data[-1] = 1
            self.assertNotEqual(captured, state)
            self.assertNotEqual(captured, b"")

    def test_declared_npy_extent_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npy"
            path.write_bytes(epoch.h.npy_header(4) + b"abc")
            with self.assertRaises(AssertionError):
                epoch.MappedState.load(path)


if __name__ == "__main__":
    unittest.main()
