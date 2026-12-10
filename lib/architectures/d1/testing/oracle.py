# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent actual Q4/Q6 arithmetic policies; scalar-anchored wire decode.

The stored Q8_1 sum has its own half rounding and is retained separately.
Callers provide only immutable GGUF bytes and frozen CPU input arrays.
"""

import math
import numpy as np


def decode(wire, tag, width, rows, h):
    size = {12: 144, 14: 210}[tag]
    b = np.frombuffer(wire, np.uint8).reshape(-1, size)
    k = np.arange(256)
    if tag == 12:
        group, lane = k // 32, k % 32
        z = b[:, 4:16].astype(np.int32)
        sc = np.empty((len(b), 8), np.int32)
        mn = np.empty_like(sc)
        sc[:, :4] = z[:, :4] & 63
        mn[:, :4] = z[:, 4:8] & 63
        sc[:, 4:] = (z[:, 8:12] & 15) | ((z[:, :4] >> 6) << 4)
        mn[:, 4:] = (z[:, 8:12] >> 4) | ((z[:, 4:8] >> 6) << 4)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        scale = (d * sc.astype(np.float32)).astype(np.float64)[:, group]
        minimum = (m * mn.astype(np.float32)).astype(np.float64)[:, group]
        code = (b[:, 16 + (group // 2) * 32 + lane] >> (4 * (group % 2))) & 15
    else:
        half, rem = k // 128, k % 128
        quarter, lane = rem // 32, rem % 32
        low = b[:, half * 64 + (quarter % 2) * 32 + lane]
        high = b[:, 128 + half * 32 + lane]
        code = (
            ((low >> (4 * (quarter // 2))) & 15) | (((high >> (2 * quarter)) & 3) << 4)
        ).astype(np.int32) - 32
        signed = (
            b[:, 192 + half * 8 + quarter * 2 + lane // 16]
            .view(np.int8)
            .astype(np.float32)
        )
        d = b[:, 208:210].copy().view("<f2").astype(np.float32)
        scale = (d * signed).astype(np.float64)
        minimum = 0
    values = code.astype(np.float64) * scale - minimum
    for index in sorted(set(np.linspace(0, len(b) - 1, 8, dtype=int))):
        expected = []
        for k in range(256):
            q, d, m = h.decode(bytes(b[index]), tag, k)
            expected.append(q * d - m)
        assert np.array_equal(values[index], np.array(expected)), (
            tag,
            index,
            "scalar anchor",
        )
    return values.reshape(rows, width)


def matrix(inputs, wire, tag, width, outputs, scalar, scaled_half=False):
    decoded = decode(wire, tag, width, outputs, scalar)
    if scaled_half:
        # Selected ordinary arithmetic1 stages BOTH activations and decoded
        # weights to half. These bounded layer activations need no range scale.
        assert np.max(np.abs(inputs)) < 16384 and np.max(np.abs(decoded)) < 65504
        return (
            np.asarray(inputs, np.float16).astype(np.float64)
            @ decoded.astype(np.float16).astype(np.float64).T
        ).astype(np.float32)
    operands, corrections = [], []
    for row in inputs:
        row = list(map(float, row))
        # Canonical packing stores a half scale even when it rounds to zero.
        # Integer quantization still uses the finite original F32 scale.
        q, metadata = [], []
        for start in range(0, len(row), 32):
            xs = row[start : start + 32]
            maximum = max(map(abs, xs))
            d = scalar.F(maximum / 127)
            assert all(map(math.isfinite, xs)) and (not maximum or d > 0)
            inverse = scalar.F(1 / d) if maximum else 0
            codes = []
            for x in xs:
                ratio = scalar.F(x * inverse)
                codes.append(
                    math.floor(ratio + 0.5) if ratio >= 0 else math.ceil(ratio - 0.5)
                )
            q.extend(codes)
            metadata.append((scalar.H(d), sum(codes)))
        operands.append(
            np.array(q, np.float64)
            * np.repeat(np.array([a[0] for a in metadata], np.float64), 32)
        )
        corrections.append(
            [
                scalar.H(
                    scalar.F(
                        scalar.F(max(map(abs, row[start : start + 32])) / 127) * total
                    )
                )
                - d * total
                for start, (d, total) in zip(range(0, len(row), 32), metadata)
            ]
        )
    result = np.array(operands) @ decoded.T
    if tag == 12:
        blocks = np.frombuffer(wire, np.uint8).reshape(-1, 144)
        minimum = blocks[:, 2:4].copy().view("<f2").astype(np.float64)
        z = blocks[:, 4:16].astype(np.int32)
        mn = np.empty((len(blocks), 8), np.int32)
        mn[:, :4] = z[:, 4:8] & 63
        mn[:, 4:] = (z[:, 8:12] >> 4) | ((z[:, 4:8] >> 6) << 4)
        result += (
            np.array(corrections) @ (-minimum * mn).reshape(outputs, width // 32).T
        )
    return result.astype(np.float32)


def rms(inputs, gamma, epsilon, scalar):
    F = scalar.F
    output = []
    for row in inputs:
        mean = F(math.fsum(F(float(x) * float(x)) for x in row) / len(row))
        inverse = F(1 / math.sqrt(F(mean + epsilon)))
        output.append([F(F(float(x) * inverse) * float(g)) for x, g in zip(row, gamma)])
    return np.array(output, dtype=np.float32)


def swiglu(gate, up):
    gate = gate.astype(np.float64)
    sigmoid = np.exp(-np.logaddexp(0, -gate))
    return ((gate * sigmoid).astype(np.float32) * up).astype(np.float32)


def prepare_heads(raw, gamma, positions, base, factors, scalar):
    """Independent RMS and mathematical NeoX rotation at question positions."""
    shape = raw.shape
    normal = rms(raw.reshape(-1, 128), gamma, scalar.F(1e-5), scalar).reshape(shape)
    step = scalar.F(-2 * math.log(base) / 128)
    frequency = np.exp(
        np.array([scalar.F(j * step) for j in range(64)], np.float64)
    ).astype(np.float32)
    angles = (np.array(positions, np.float32)[:, None] * frequency).astype(np.float32)
    angles = (angles / factors).astype(np.float32).astype(np.float64)
    cosine, sine = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
    low, high = normal[..., :64].astype(np.float64), normal[..., 64:].astype(np.float64)
    return np.concatenate(
        [low * cosine - high * sine, high * cosine + low * sine], axis=2
    ).astype(np.float32)


def attend(query, key, value, gate, groups, window):
    output = np.zeros_like(query)
    for start, length in groups:
        for row in range(start, start + length):
            begin = max(start, row + 1 - window) if window else start
            stop = row + 1 if window else start + length
            for head in range(16):
                khead = head // 4
                scores = key[begin:stop, khead].astype(np.float64) @ query[
                    row, head
                ].astype(np.float64)
                scores *= float(np.float32(1 / math.sqrt(128)))
                probabilities = np.exp(scores - scores.max())
                probabilities /= probabilities.sum()
                sigmoid = math.exp(-np.logaddexp(0, -float(gate[row, head])))
                output[row, head] = (
                    probabilities @ value[begin:stop, khead].astype(np.float64)
                ) * sigmoid
    return output.reshape(len(output), 2048)


class ActualModel:
    """Bounded CPU model over original GGUF ranges, without runtime imports."""

    def __init__(self, asset, records, scalar, static_capacity=1):
        self.asset, self.records, self.scalar = asset, records, scalar
        self.static_capacity = static_capacity

    def read(self, name):
        record = self.records[name]
        count = math.prod(record["dims"])
        size = (
            count * 4
            if record["type"] == 0
            else count // 256 * {12: 144, 14: 210}[record["type"]]
        )
        with self.asset.open("rb") as stream:
            stream.seek(record["absolute_offset"])
            wire = stream.read(size)
        assert len(wire) == size
        return wire

    def vector(self, name):
        return np.frombuffer(self.read(name), "<f4")

    def matrix(self, inputs, name):
        record = self.records[name]
        width, outputs = record["dims"]
        # Mirrors the source-backed selection for this admitted Q4/Q6 fixture;
        # static capacity, rather than the current active prefix, chooses policy.
        regular = (
            16 < self.static_capacity <= 512
            and 64 <= width <= 32768
            and width % 64 == 0
            and 64 <= outputs <= 32768
            and outputs % 64 == 0
            and record["type"] in (12, 14)
            and width % 256 == 0
        )
        return matrix(
            inputs,
            self.read(name),
            record["type"],
            width,
            outputs,
            self.scalar,
            scaled_half=regular,
        )

    def norm(self, inputs, name):
        return rms(inputs, self.vector(name), self.scalar.F(1e-5), self.scalar)

    def conv(self, inputs, layer, groups):
        prefix = f"blk.{layer}.shortconv."
        bcx = self.matrix(inputs, prefix + "in_proj.weight").reshape(-1, 3, 2048)
        weight = self.vector(prefix + "conv.weight").reshape(2048, 7)
        convolved = np.zeros((len(inputs), 2048), np.float32)
        for start, length in groups:
            for row in range(start, start + length):
                for channel in range(2048):
                    acc = 0.0
                    for tap in range(7):
                        source = row - (6 - tap)
                        product = (
                            self.scalar.F(
                                float(bcx[source, 0, channel])
                                * float(bcx[source, 2, channel])
                            )
                            if source >= start
                            else 0.0
                        )
                        acc = self.scalar.fmadd(
                            float(weight[channel, tap]), product, acc
                        )
                    convolved[row, channel] = self.scalar.F(
                        float(bcx[row, 1, channel]) * acc
                    )
        return self.matrix(convolved, prefix + "out_proj.weight")

    def attention(self, inputs, layer, groups):
        prefix = f"blk.{layer}."
        q = self.matrix(inputs, prefix + "attn_q.weight").reshape(-1, 16, 128)
        k = self.matrix(inputs, prefix + "attn_k.weight").reshape(-1, 4, 128)
        v = self.matrix(inputs, prefix + "attn_v.weight").reshape(-1, 4, 128)
        gate = self.matrix(inputs, prefix + "attn_gate.weight")
        local = layer % 4 == 0
        factors = np.ones(64, np.float32) if local else self.vector("rope_freqs.weight")
        positions = [
            row - start
            for start, length in groups
            for row in range(start, start + length)
        ]
        q = prepare_heads(
            q,
            self.vector(prefix + "attn_q_norm.weight"),
            positions,
            1e4 if local else 1e6,
            factors,
            self.scalar,
        )
        k = prepare_heads(
            k,
            self.vector(prefix + "attn_k_norm.weight"),
            positions,
            1e4 if local else 1e6,
            factors,
            self.scalar,
        )
        attended = attend(q, k, v, gate, groups, 256 if local else 0)
        return self.matrix(attended, prefix + "attn_output.weight")

    def ffn(self, inputs, layer):
        prefix = f"blk.{layer}."
        normal = self.norm(inputs, prefix + "ffn_norm.weight")
        gate = self.matrix(normal, prefix + "ffn_gate.weight")
        up = self.matrix(normal, prefix + "ffn_up.weight")
        down = self.matrix(swiglu(gate, up), prefix + "ffn_down.weight")
        return self.norm(down, prefix + "post_ffw_norm.weight")

    def layer(self, inputs, layer, groups):
        prefix = f"blk.{layer}."
        normal = self.norm(inputs, prefix + "attn_norm.weight")
        mixed = (
            self.attention(normal, layer, groups)
            if layer >= 2 and layer % 2 == 0
            else self.conv(normal, layer, groups)
        )
        first_delta = self.norm(mixed, prefix + "post_attention_norm.weight")
        after_first = (inputs + first_delta).astype(np.float32)
        second_delta = self.ffn(after_first, layer)
        output = (after_first + second_delta).astype(np.float32)
        return first_delta, second_delta, output
