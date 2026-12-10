# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Bounded storage checks for the large actual-model validation runner."""

import hashlib
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location(
    "epoch_validation", Path(__file__).with_name("run_epoch_validation.py")
)
epoch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(epoch)


class MellumPrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.layout = dict(
            family="mellum",
            tokens=32,
            context=1152,
            decode_root="generated.mellum_decode_epoch",
        )
        names = (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
        self.args = SimpleNamespace(
            mellum_prefill_window=True,
            same_root_window=True,
            decode_root=self.layout["decode_root"],
            **dict.fromkeys(names, False),
        )

    def test_exact_profile_is_admitted(self):
        epoch.mellum_prefill_validation_mode(self.args, self.layout)

    def test_wrong_geometry_family_or_root_is_rejected(self):
        for key, value in (
            ("family", "laguna"),
            ("tokens", 8),
            ("context", 1088),
            ("decode_root", "other"),
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.mellum_prefill_validation_mode(
                    self.args, dict(self.layout, **{key: value})
                )
        self.args.decode_root = None
        with self.assertRaises(AssertionError):
            epoch.mellum_prefill_validation_mode(self.args, self.layout)

    def test_mixed_modes_and_missing_same_root_are_rejected(self):
        for key in vars(self.args):
            if key in ("mellum_prefill_window", "decode_root"):
                continue
            args = SimpleNamespace(**vars(self.args))
            setattr(args, key, key != "same_root_window")
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.mellum_prefill_validation_mode(args, self.layout)

    def test_disabled_mode_preserves_other_profiles(self):
        epoch.mellum_prefill_validation_mode(
            SimpleNamespace(mellum_prefill_window=False), {}
        )


class LagunaPrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.layout = dict(
            family="laguna",
            tokens=32,
            context=640,
            decode_root="generated.laguna_decode_epoch",
        )
        names = (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
        self.args = SimpleNamespace(
            mellum_prefill_window=False,
            laguna_prefill_window=True,
            same_root_window=True,
            decode_root=self.layout["decode_root"],
            **dict.fromkeys(names, False),
        )

    def test_exact_profile_is_admitted(self):
        epoch.laguna_prefill_validation_mode(self.args, self.layout)

    def test_wrong_geometry_family_or_root_is_rejected(self):
        for key, value in (
            ("family", "mellum"),
            ("tokens", 8),
            ("context", 576),
            ("decode_root", "other"),
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.laguna_prefill_validation_mode(
                    self.args, dict(self.layout, **{key: value})
                )
        self.args.decode_root = None
        with self.assertRaises(AssertionError):
            epoch.laguna_prefill_validation_mode(self.args, self.layout)

    def test_mixed_modes_and_missing_same_root_are_rejected(self):
        for key in vars(self.args):
            if key in ("laguna_prefill_window", "decode_root"):
                continue
            args = SimpleNamespace(**vars(self.args))
            setattr(args, key, key != "same_root_window")
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.laguna_prefill_validation_mode(args, self.layout)

    def test_disabled_mode_preserves_other_profiles(self):
        epoch.laguna_prefill_validation_mode(
            SimpleNamespace(laguna_prefill_window=False), {}
        )


class Qwen2VLPrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.layout = dict(
            family="qwen2vl",
            tokens=32,
            context=512,
            decode_root="generated.qwen2vl_decode_epoch",
        )
        names = (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
        self.args = SimpleNamespace(
            mellum_prefill_window=False,
            laguna_prefill_window=False,
            qwen2vl_prefill=True,
            same_root_window=False,
            decode_root=self.layout["decode_root"],
            **dict.fromkeys(names, False),
        )

    def test_exact_profile_is_admitted(self):
        epoch.qwen2vl_prefill_validation_mode(self.args, self.layout)

    def test_wrong_geometry_family_or_root_is_rejected(self):
        for key, value in (
            ("family", "mellum"),
            ("tokens", 8),
            ("context", 576),
            ("decode_root", "other"),
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.qwen2vl_prefill_validation_mode(
                    self.args, dict(self.layout, **{key: value})
                )
        self.args.decode_root = None
        with self.assertRaises(AssertionError):
            epoch.qwen2vl_prefill_validation_mode(self.args, self.layout)

    def test_mixed_modes_are_rejected(self):
        for key in vars(self.args):
            if key in ("qwen2vl_prefill", "decode_root"):
                continue
            args = SimpleNamespace(**vars(self.args))
            setattr(args, key, True)
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.qwen2vl_prefill_validation_mode(args, self.layout)

    def test_disabled_mode_preserves_other_profiles(self):
        epoch.qwen2vl_prefill_validation_mode(
            SimpleNamespace(qwen2vl_prefill=False), {}
        )

    def test_minicpm_profile_cannot_overlap(self):
        self.args.minicpm3_prefill = True
        with self.assertRaises(AssertionError):
            epoch.qwen2vl_prefill_validation_mode(self.args, self.layout)

    def test_phi_prefill_cannot_overlap(self):
        self.args.phi3_prefill = True
        with self.assertRaises(AssertionError):
            epoch.qwen2vl_prefill_validation_mode(self.args, self.layout)

    def test_muse_prefill_cannot_overlap(self):
        self.args.muse_prefill = True
        with self.assertRaises(AssertionError):
            epoch.qwen2vl_prefill_validation_mode(self.args, self.layout)


class MiniCpm3PrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.layout = dict(
            family="minicpm3",
            tokens=32,
            context=512,
            decode_root="generated.minicpm3_decode_epoch",
        )
        names = (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
        self.args = SimpleNamespace(
            mellum_prefill_window=False,
            laguna_prefill_window=False,
            qwen2vl_prefill=False,
            minicpm3_prefill=True,
            same_root_window=False,
            decode_root=self.layout["decode_root"],
            **dict.fromkeys(names, False),
        )

    def test_exact_profile_is_admitted(self):
        epoch.minicpm3_prefill_validation_mode(self.args, self.layout)

    def test_wrong_geometry_family_or_root_is_rejected(self):
        for key, value in (
            ("family", "mellum"),
            ("tokens", 8),
            ("context", 576),
            ("decode_root", "other"),
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.minicpm3_prefill_validation_mode(
                    self.args, dict(self.layout, **{key: value})
                )
        self.args.decode_root = None
        with self.assertRaises(AssertionError):
            epoch.minicpm3_prefill_validation_mode(self.args, self.layout)

    def test_mixed_modes_are_rejected(self):
        for key in vars(self.args):
            if key in ("minicpm3_prefill", "decode_root"):
                continue
            args = SimpleNamespace(**vars(self.args))
            setattr(args, key, True)
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.minicpm3_prefill_validation_mode(args, self.layout)

    def test_disabled_mode_preserves_other_profiles(self):
        epoch.minicpm3_prefill_validation_mode(
            SimpleNamespace(minicpm3_prefill=False), {}
        )

    def test_phi_prefill_cannot_overlap(self):
        self.args.phi3_prefill = True
        with self.assertRaises(AssertionError):
            epoch.minicpm3_prefill_validation_mode(self.args, self.layout)

    def test_muse_prefill_cannot_overlap(self):
        self.args.muse_prefill = True
        with self.assertRaises(AssertionError):
            epoch.minicpm3_prefill_validation_mode(self.args, self.layout)


class Phi3PrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.layout = dict(
            family="phi3",
            tokens=32,
            context=512,
            decode_root="generated.phi3_decode_epoch",
        )
        names = (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
        self.args = SimpleNamespace(
            mellum_prefill_window=False,
            laguna_prefill_window=False,
            qwen2vl_prefill=False,
            minicpm3_prefill=False,
            phi3_prefill=True,
            same_root_window=False,
            decode_root=self.layout["decode_root"],
            **dict.fromkeys(names, False),
        )

    def test_exact_profile_is_admitted(self):
        epoch.phi3_prefill_validation_mode(self.args, self.layout)

    def test_wrong_geometry_family_or_root_is_rejected(self):
        for key, value in (
            ("family", "mellum"),
            ("tokens", 8),
            ("context", 576),
            ("decode_root", "other"),
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.phi3_prefill_validation_mode(
                    self.args, dict(self.layout, **{key: value})
                )
        self.args.decode_root = None
        with self.assertRaises(AssertionError):
            epoch.phi3_prefill_validation_mode(self.args, self.layout)

    def test_mixed_modes_are_rejected(self):
        for key in vars(self.args):
            if key in ("phi3_prefill", "decode_root"):
                continue
            args = SimpleNamespace(**vars(self.args))
            setattr(args, key, True)
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.phi3_prefill_validation_mode(args, self.layout)

    def test_disabled_mode_preserves_other_profiles(self):
        epoch.phi3_prefill_validation_mode(SimpleNamespace(phi3_prefill=False), {})

    def test_muse_prefill_cannot_overlap(self):
        self.args.muse_prefill = True
        with self.assertRaises(AssertionError):
            epoch.phi3_prefill_validation_mode(self.args, self.layout)


class MusePrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.layout = dict(
            family="muse-glimmer",
            tokens=32,
            context=512,
            decode_root="generated.muse-glimmer_decode_epoch",
        )
        names = (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
        self.args = SimpleNamespace(
            mellum_prefill_window=False,
            laguna_prefill_window=False,
            qwen2vl_prefill=False,
            minicpm3_prefill=False,
            muse_prefill=True,
            phi3_prefill=False,
            same_root_window=False,
            decode_root=self.layout["decode_root"],
            **dict.fromkeys(names, False),
        )

    def test_exact_profile_is_admitted(self):
        epoch.muse_prefill_validation_mode(self.args, self.layout)

    def test_wrong_geometry_family_or_root_is_rejected(self):
        for key, value in (
            ("family", "mellum"),
            ("tokens", 8),
            ("context", 576),
            ("decode_root", "other"),
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.muse_prefill_validation_mode(
                    self.args, dict(self.layout, **{key: value})
                )
        self.args.decode_root = None
        with self.assertRaises(AssertionError):
            epoch.muse_prefill_validation_mode(self.args, self.layout)

    def test_mixed_modes_are_rejected(self):
        for key in vars(self.args):
            if key in ("muse_prefill", "decode_root"):
                continue
            args = SimpleNamespace(**vars(self.args))
            setattr(args, key, True)
            with self.subTest(key=key), self.assertRaises(AssertionError):
                epoch.muse_prefill_validation_mode(args, self.layout)

    def test_disabled_mode_preserves_other_profiles(self):
        epoch.muse_prefill_validation_mode(SimpleNamespace(muse_prefill=False), {})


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


class Lfm3WindowTest(unittest.TestCase):
    def setUp(self):
        self.windows = [0, 256, 0, 256, 0, 256, 0, 256, 0, 256, 0]
        self.layout = {
            "family": "lfm3",
            "tokens": 128,
            "context": 512,
            "decode_root": "generated.lfm3_decode_epoch",
            "attention_windows": self.windows,
            "attention_layers": 11,
            "global_attention_layers": 6,
            "convolution_layers": 13,
        }
        self.facts = {
            "loomify.model.attention_layer_count": 11,
            "loomify.model.layer_count": 24,
        }
        self.args = SimpleNamespace(
            decode_root=self.layout["decode_root"],
            lfm3_window_continuation=False,
            **{
                name: False
                for name in (
                    "specialized_qwen",
                    "ordinary_shapes",
                    "ordinary_shapes_reference",
                    "ordinary_offsets_only",
                    "phi_late_history",
                    "phi_preflight",
                    "singleton_late_history",
                    "same_root_window",
                    "llama_continuation",
                    "stateful_shapes_preflight",
                    "stateful_regime_diagnostic",
                    "stateful_regime_validation",
                    "ordinary_short_benchmarks_only",
                    "benchmark_tool",
                )
            },
        )

    def test_default_and_explicit_mode_use_actual_parser_destination(self):
        epoch.lfm3_validation_mode(self.args, self.layout)
        self.args.lfm3_window_continuation = True
        epoch.lfm3_validation_mode(self.args, self.layout)
        self.args.same_root_window = True
        with self.assertRaises(AssertionError):
            epoch.lfm3_validation_mode(self.args, self.layout)

    def test_mode_rejects_other_family_profile_and_missing_decode_root(self):
        self.args.lfm3_window_continuation = True
        for field, value in (("family", "llama"), ("tokens", 8), ("context", 4096)):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                epoch.lfm3_validation_mode(
                    self.args, dict(self.layout, **{field: value})
                )
        self.args.decode_root = None
        with self.assertRaises(AssertionError):
            epoch.lfm3_validation_mode(self.args, self.layout)

    def test_attention_windows_validate_hybrid_counts_and_local_contract(self):
        self.assertEqual(
            epoch.lfm3_attention_windows(self.layout, self.facts), tuple(self.windows)
        )
        for field, value in (
            ("attention_layers", 24),
            ("global_attention_layers", 5),
            ("convolution_layers", 12),
            ("attention_windows", self.windows[:-1]),
            ("attention_windows", [0] * 11),
            ("attention_windows", [0, 512] + self.windows[2:]),
            ("attention_windows", [False] + self.windows[1:]),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(AssertionError),
            ):
                epoch.lfm3_attention_windows(
                    dict(self.layout, **{field: value}), self.facts
                )
        for field, value in (
            ("loomify.model.layer_count", 25),
            ("loomify.model.attention_layer_count", 24),
        ):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                epoch.lfm3_attention_windows(
                    self.layout, dict(self.facts, **{field: value})
                )
        missing = dict(self.layout)
        del missing["attention_windows"]
        with self.assertRaises(KeyError):
            epoch.lfm3_attention_windows(missing, self.facts)

    def test_expired_ranges_use_attention_ordinals_and_actual_mapping(self):
        kv_begin, token_bytes, physical_zero = 640512, 1024, 192
        ranges = epoch.lfm3_expired_local_ranges(
            self.windows, kv_begin, 512, token_bytes, physical_zero
        )
        expected = tuple(
            (
                kv_begin + (plane * 512 + physical_zero) * token_bytes,
                kv_begin + (plane * 512 + physical_zero + 1) * token_bytes,
            )
            for plane in (2, 3, 6, 7, 10, 11, 14, 15, 18, 19)
        )
        self.assertEqual(ranges, expected)
        self.assertEqual(len(ranges), 10)
        self.assertTrue(
            all(low >= kv_begin and high - low == token_bytes for low, high in ranges)
        )

    def test_only_unchanged_injected_ranges_are_restored_in_copy(self):
        ranges = epoch.lfm3_expired_local_ranges(self.windows, 32, 512, 2, 192)
        original = bytes(32 + 22 * 512 * 2 + 32)
        baseline = bytearray(original)
        baseline[8] = 91  # Stand-in for an independently checked current write.
        poisoned = bytearray(original)
        actual = bytearray(baseline)
        for low, high in ranges:
            poisoned[low:high] = b"\x55\x7e"
            actual[low:high] = poisoned[low:high]
        before = bytes(actual)
        restored = epoch.lfm3_restore_injected_copy(original, poisoned, actual, ranges)
        self.assertEqual(restored, baseline)
        self.assertEqual(bytes(actual), before)
        self.assertNotEqual(
            hashlib.sha256(actual).digest(), hashlib.sha256(restored).digest()
        )
        actual[9] = 77
        restored = epoch.lfm3_restore_injected_copy(original, poisoned, actual, ranges)
        self.assertNotEqual(
            restored, baseline
        )  # Unrelated corruption survives normalization.
        actual[ranges[0][0]] ^= 1
        with self.assertRaises(AssertionError):
            epoch.lfm3_restore_injected_copy(original, poisoned, actual, ranges)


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
