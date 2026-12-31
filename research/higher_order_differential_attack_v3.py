"""Second- and third-order differential attack against the full v3.1 permutation.

For k independent input directions, evaluate the XOR derivative over all 2**k
corners of the input cube. Compare both derivative Hamming weights and the
largest output-coordinate bias with a matched random-permutation null:
the XOR of the same number of distinct uniformly sampled output states.

This is an empirical distinguisher screen, not a proof or a sponge/key attack.
"""
from __future__ import annotations

import math
import random
from statistics import mean, stdev

import numpy as np

from pqc_neural.sponge_v3 import STATE_BITS, _MASK_STATE, _permute_int

WIDTH = STATE_BITS
SAMPLES = 256
NULL_REPLICATES = 128
SEED = 0xD1FF3A7
MASK = _MASK_STATE

# Each tuple contains independent input directions. Families deliberately
# span neuron-only, topology-only, mixed, and adjacent-coordinate cases.
FAMILIES = {
    "order2_neuron_neuron": (1 << 0, 1 << 127),
    "order2_neuron_topology": (1 << 63, 1 << (128 + (WIDTH - 128) // 2)),
    "order2_topology_topology": (1 << 128, 1 << (WIDTH - 1)),
    "order2_adjacent_topology": (1 << (128 + 700), 1 << (128 + 701)),
    "order3_neurons": (1 << 0, 1 << 63, 1 << 127),
    "order3_mixed": (1 << 0, 1 << 128, 1 << (WIDTH - 1)),
    "order3_topology": (1 << 128, 1 << (128 + (WIDTH - 128) // 2), 1 << (WIDTH - 1)),
}


def bit_matrix(values: list[int]) -> np.ndarray:
    packed = np.empty((len(values), (WIDTH + 7) // 8), dtype=np.uint8)
    for i, value in enumerate(values):
        packed[i] = np.frombuffer(
            value.to_bytes((WIDTH + 7) // 8, "little"), dtype=np.uint8
        )
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :WIDTH]


def derivative(state: int, directions: tuple[int, ...]) -> int:
    result = 0
    for mask in range(1 << len(directions)):
        corner = state
        for j, direction in enumerate(directions):
            if (mask >> j) & 1:
                corner ^= direction
        result ^= _permute_int(corner)
    return result


def actual_batch(directions: tuple[int, ...], rng: random.Random):
    values = [
        derivative(rng.getrandbits(WIDTH) & MASK, directions)
        for _ in range(SAMPLES)
    ]
    matrix = bit_matrix(values)
    weights = np.unpackbits(
        np.array([v.to_bytes((WIDTH + 7) // 8, "little") for v in values], dtype=np.uint8),
        axis=1, bitorder="little"
    )[:, :WIDTH].sum(axis=1)
    biases = np.abs(matrix.mean(axis=0) - 0.5)
    return weights, float(biases.max()), int(biases.argmax())


def null_batch(order: int, rng: random.Random):
    corner_count = 1 << order
    values = []
    for _ in range(SAMPLES):
        outputs = set()
        while len(outputs) < corner_count:
            outputs.add(rng.getrandbits(WIDTH) & MASK)
        derivative_value = 0
        for output in outputs:
            derivative_value ^= output
        values.append(derivative_value)
    matrix = bit_matrix(values)
    weights = matrix.sum(axis=1)
    biases = np.abs(matrix.mean(axis=0) - 0.5)
    return weights, float(biases.max())


def main():
    actual_rng = random.Random(SEED)
    null_rng = random.Random(SEED ^ 0xA5A5A5A5)
    print("HIGHER_ORDER_FULL_PERMUTATION_DIFFERENTIAL_ATTACK")
    print(
        f"STATE_BITS={WIDTH} SAMPLES_PER_FAMILY={SAMPLES} "
        f"NULL_REPLICATES={NULL_REPLICATES} SEED={SEED}"
    )

    null_by_order = {}
    for order in (2, 3):
        mean_weights = []
        max_biases = []
        for _ in range(NULL_REPLICATES):
            weights, max_bias = null_batch(order, null_rng)
            mean_weights.append(float(weights.mean()))
            max_biases.append(max_bias)
        null_by_order[order] = (np.array(mean_weights), np.array(max_biases))
        print(
            f"NULL order={order} corners={1 << order} "
            f"mean_weight_mean={np.mean(mean_weights):.3f} "
            f"mean_weight_sd={np.std(mean_weights, ddof=1):.3f} "
            f"mean_weight_q025={np.quantile(mean_weights, .025):.3f} "
            f"mean_weight_q975={np.quantile(mean_weights, .975):.3f} "
            f"max_bias_q95={np.quantile(max_biases, .95):.5f} "
            f"max_bias_max={np.max(max_biases):.5f}"
        )

    for name, directions in FAMILIES.items():
        order = len(directions)
        weights, max_bias, max_bit = actual_batch(directions, actual_rng)
        null_means, null_biases = null_by_order[order]
        null_mean = float(null_means.mean())
        null_sd = float(null_means.std(ddof=1))
        z = (float(weights.mean()) - null_mean) / null_sd
        bias_q95 = float(np.quantile(null_biases, .95))
        print(
            f"FAMILY={name} order={order} corners={1 << order} "
            f"mean_weight={weights.mean():.3f} sd={weights.std(ddof=1):.3f} "
            f"min={weights.min()} max={weights.max()} "
            f"null_mean={null_mean:.3f} null_mean_sd={null_sd:.3f} "
            f"batch_mean_z={z:+.3f} "
            f"max_abs_output_bit_bias={max_bias:.5f} bit={max_bit} "
            f"null_max_bias_q95={bias_q95:.5f} "
            f"bias_q95_ratio={max_bias / bias_q95:.3f}"
        )


if __name__ == "__main__":
    main()
