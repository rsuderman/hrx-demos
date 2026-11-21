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
