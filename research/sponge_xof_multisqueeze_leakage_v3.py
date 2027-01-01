"""Sponge-level XOF stream leakage screen.

Samples consecutive 256-bit squeeze blocks for random framed messages and
compares per-block bit bias and same-coordinate cross-block correlations
against an independent random-stream null. This is a statistical screen,
not a state-recovery attack or a security proof.
"""
from __future__ import annotations

import random
import numpy as np

from pqc_neural.sponge_v3 import neural_sponge_xof, RATE_BYTES

SAMPLES = 256
BLOCKS = 6
NULL_REPLICATES = 128
SEED = 0x5850465354524541
WIDTH = RATE_BYTES * 8


def measure(matrix: np.ndarray) -> tuple[float, tuple[int, int, int], float]:
    # matrix shape: samples x blocks x output bits
    block_bias = np.abs(matrix.mean(axis=0) - 0.5)
    max_bias = float(block_bias.max())
    max_corr = -1.0
    max_location = (-1, -1, -1)
    for a in range(BLOCKS):
        for b in range(a + 1, BLOCKS):
            xa = matrix[:, a, :].astype(np.float64)
            xb = matrix[:, b, :].astype(np.float64)
            xa -= xa.mean(axis=0)
            xb -= xb.mean(axis=0)
            denom = np.sqrt((xa * xa).sum(axis=0) * (xb * xb).sum(axis=0))
            valid = denom > 0
            corr = np.zeros(WIDTH)
            corr[valid] = np.abs((xa * xb).sum(axis=0)[valid] / denom[valid])
            bit = int(corr.argmax())
            if float(corr[bit]) > max_corr:
                max_corr = float(corr[bit])
                max_location = (a, b, bit)
    return max_bias, max_location, max_corr


def random_matrix(rng: random.Random) -> np.ndarray:
    values = np.empty((SAMPLES, BLOCKS, WIDTH), dtype=np.uint8)
    for i in range(SAMPLES):
        for j in range(BLOCKS):
            values[i, j] = np.fromiter(
                ((rng.getrandbits(1)) for _ in range(WIDTH)),
                dtype=np.uint8, count=WIDTH
            )
    return values


def main():
    actual_rng = random.Random(SEED)
    null_rng = random.Random(SEED ^ 0xA5A5A5A5)
    actual = np.empty((SAMPLES, BLOCKS, WIDTH), dtype=np.uint8)
    for i in range(SAMPLES):
        message = actual_rng.getrandbits(256).to_bytes(32, "little")
        stream = neural_sponge_xof(message, BLOCKS * RATE_BYTES, domain=b"xof-stream-audit")
        for j in range(BLOCKS):
            actual[i, j] = np.unpackbits(
                np.frombuffer(stream[j * RATE_BYTES:(j + 1) * RATE_BYTES], dtype=np.uint8),
                bitorder="little"
            )
    actual_bias, actual_location, actual_corr = measure(actual)

    null_biases = []
    null_corrs = []
    for _ in range(NULL_REPLICATES):
        matrix = random_matrix(null_rng)
        bias, _, corr = measure(matrix)
        null_biases.append(bias)
        null_corrs.append(corr)

    print("SPONGE_XOF_MULTI_SQUEEZE_LEAKAGE_SCREEN")
    print(f"SAMPLES={SAMPLES} BLOCKS={BLOCKS} BITS_PER_BLOCK={WIDTH} NULL_REPLICATES={NULL_REPLICATES}")
    print(f"ACTUAL max_block_bit_bias={actual_bias:.5f} max_same_coordinate_cross_block_corr={actual_corr:.5f} location={actual_location}")
    print(f"NULL max_block_bit_bias_q95={np.quantile(null_biases, .95):.5f} max={max(null_biases):.5f}")
    print(f"NULL max_cross_block_corr_q95={np.quantile(null_corrs, .95):.5f} max={max(null_corrs):.5f}")
    print(f"BIAS_RATIO={actual_bias / np.quantile(null_biases, .95):.3f}")
    print(f"CORR_RATIO={actual_corr / np.quantile(null_corrs, .95):.3f}")


if __name__ == "__main__":
    main()
