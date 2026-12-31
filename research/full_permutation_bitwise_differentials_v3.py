"""Full-permutation bit-bias and pair-correlation differential screen.

For fixed chosen input differences, collect P(x) XOR P(x^delta) over random
base states. Compare output-coordinate toggle biases and pairwise correlations
with uniform nonzero 3712-bit difference vectors, the random-permutation null.

This is a statistical screen only; it is not a proof or a key-recovery attack.
"""
from __future__ import annotations

import random
from itertools import combinations

import numpy as np

from pqc_neural.sponge_v3 import STATE_BITS, _MASK_STATE, _permute_int

SAMPLES = 1024
COORDINATES = 256
NULL_REPLICATES = 64
FAMILIES = {
    "neuron_bit_0": 1 << 0,
    "neuron_bit_63": 1 << 63,
    "neuron_bit_127": 1 << 127,
    "topology_bit_0": 1 << 128,
    "topology_bit_middle": 1 << (128 + (STATE_BITS - 128) // 2),
    "topology_bit_last": 1 << (STATE_BITS - 1),
}


def bits_from_ints(values: list[int]) -> np.ndarray:
    packed = np.empty((len(values), (STATE_BITS + 7) // 8), dtype=np.uint8)
    for i, value in enumerate(values):
        packed[i] = np.frombuffer(
            value.to_bytes((STATE_BITS + 7) // 8, "little"), dtype=np.uint8
        )
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :STATE_BITS].astype(np.float64)


def null_matrix(rng: random.Random) -> np.ndarray:
    # Uniform nonzero bit vectors are the exact output-difference marginal
    # for a uniformly random permutation; zero is resampled.
    values = []
    for _ in range(SAMPLES):
        value = rng.getrandbits(STATE_BITS)
        while value == 0:
            value = rng.getrandbits(STATE_BITS)
        values.append(value)
    return bits_from_ints(values)


def summarize(matrix: np.ndarray, coordinate_indices: np.ndarray):
    means = matrix.mean(axis=0)
    biases = np.abs(means - 0.5)
    centered = matrix[:, coordinate_indices] - matrix[:, coordinate_indices].mean(axis=0)
    norms = np.sqrt((centered * centered).sum(axis=0))
    denom = np.outer(norms, norms)
    corr = (centered.T @ centered) / np.where(denom == 0, 1.0, denom)
    upper = np.triu_indices(len(coordinate_indices), 1)
    pair_corr = np.abs(corr[upper])
    return float(biases.max()), int(biases.argmax()), float(pair_corr.max())


def actual_matrix(delta: int, rng: random.Random) -> np.ndarray:
    differences = []
    for _ in range(SAMPLES):
        x = rng.getrandbits(STATE_BITS) & _MASK_STATE
        differences.append(_permute_int(x) ^ _permute_int(x ^ delta))
    return bits_from_ints(differences)


def main():
    rng = random.Random(0xB17C0A5)
    coordinate_rng = random.Random(0x256B17)
    coords = np.array(sorted(coordinate_rng.sample(range(STATE_BITS), COORDINATES)))
    null_stats = [summarize(null_matrix(rng), coords) for _ in range(NULL_REPLICATES)]
    null_biases = np.array([item[0] for item in null_stats])
    null_corrs = np.array([item[2] for item in null_stats])
    bias_q95 = float(np.quantile(null_biases, 0.95))
    corr_q95 = float(np.quantile(null_corrs, 0.95))
    print("FULL_PERMUTATION_BITWISE_DIFFERENTIAL_SCREEN")
    print(
        f"STATE_BITS={STATE_BITS} SAMPLES={SAMPLES} NULL_REPLICATES={NULL_REPLICATES} "
        f"PAIRWISE_COORDINATES={COORDINATES} PAIRS={COORDINATES*(COORDINATES-1)//2}"
    )
    print(
        f"NULL bias_median={np.median(null_biases):.5f} bias_q95={bias_q95:.5f} "
        f"bias_max={null_biases.max():.5f} "
        f"pair_phi_median={np.median(null_corrs):.5f} "
        f"pair_phi_q95={corr_q95:.5f} pair_phi_max={null_corrs.max():.5f}"
    )
    for name, delta in FAMILIES.items():
        matrix = actual_matrix(delta, rng)
        max_bias, bit, max_corr = summarize(matrix, coords)
        print(
            f"FAMILY={name} max_abs_bit_bias={max_bias:.5f} bit={bit} "
            f"null_bias_q95={bias_q95:.5f} bias_q95_ratio={max_bias/bias_q95:.3f} "
            f"max_abs_pair_phi={max_corr:.5f} null_pair_phi_q95={corr_q95:.5f} "
            f"correlation_q95_ratio={max_corr/corr_q95:.3f}"
        )


if __name__ == "__main__":
    main()
