"""Expanded full-permutation differential probe.

For fixed one-bit input differences, samples random base states and measures:
- output Hamming-weight distribution;
- per-output-bit toggle bias over all 3712 coordinates;
- pairwise correlations across a deterministic 256-coordinate subset;
- repeated output differences.

This is a screening experiment, not a proof or a complete differential
distribution table. It intentionally makes no security claim.
"""
from __future__ import annotations

import math
import random

from pqc_neural.sponge_v3 import STATE_BITS, NEURONS, _permute_int

SAMPLES = 256
COORDINATES = 256
DELTAS = {
    "neuron_0": 1 << 0,
    "neuron_1": 1 << 1,
    "neuron_7": 1 << 7,
    "neuron_63": 1 << 63,
    "neuron_127": 1 << 127,
    "topology_first": 1 << NEURONS,
    "topology_middle": 1 << (NEURONS + 7 * 256),
    "topology_last": 1 << (STATE_BITS - 1),
}


def selected_coordinates():
    neuron = list(range(NEURONS))
    topology_count = COORDINATES - len(neuron)
    topology = [
        NEURONS + (i * (STATE_BITS - NEURONS - 1)) // (topology_count - 1)
        for i in range(topology_count)
    ]
    return neuron + topology


def audit_delta(name, delta, seed, coordinates):
    rng = random.Random(seed)
    bit_counts = [0] * STATE_BITS
    column_masks = [0] * len(coordinates)
    weights = []
    differences = set()

    for sample in range(SAMPLES):
        base = rng.getrandbits(STATE_BITS)
        diff = _permute_int(base) ^ _permute_int(base ^ delta)
        differences.add(diff)
        weights.append(diff.bit_count())

        bits = diff
        while bits:
            lowest = bits & -bits
            bit_counts[lowest.bit_length() - 1] += 1
            bits ^= lowest

        for j, position in enumerate(coordinates):
            if (diff >> position) & 1:
                column_masks[j] |= 1 << sample

    max_bias = max(abs(count / SAMPLES - 0.5) for count in bit_counts)
    pair_max = (0.0, None)
    pair_count = 0
    for i in range(len(column_masks)):
        left = column_masks[i]
        n_left = left.bit_count()
        for j in range(i + 1, len(column_masks)):
            right = column_masks[j]
            n_right = right.bit_count()
            n11 = (left & right).bit_count()
            denominator = math.sqrt(
                n_left * (SAMPLES - n_left) *
                n_right * (SAMPLES - n_right)
            )
            if denominator == 0:
                continue
            phi = (SAMPLES * n11 - n_left * n_right) / denominator
            pair_count += 1
            if abs(phi) > pair_max[0]:
                pair_max = (abs(phi), (coordinates[i], coordinates[j], phi))

    print(
        "DELTA={} samples={} mean_weight={:.2f}/{} range={}..{} "
        "max_bit_bias={:.4f} distinct_differences={}/{} "
        "max_pair_phi={:.4f} pair={}".format(
            name, SAMPLES, sum(weights) / SAMPLES, STATE_BITS,
            min(weights), max(weights), max_bias, len(differences), SAMPLES,
            pair_max[0], pair_max[1]
        )
    )
    return max_bias, pair_max[0]


def main():
    coordinates = selected_coordinates()
    print("DIFFERENTIAL_PROBE samples_per_delta={} deltas={} output_coordinates={}".format(
        SAMPLES, len(DELTAS), len(coordinates)))
    print("RANDOM_PERMUTATION_REFERENCE mean_weight={:.1f}/{}".format(
        (STATE_BITS - 1) / 2, STATE_BITS))
    for index, (name, delta) in enumerate(DELTAS.items()):
        audit_delta(name, delta, 20261231 + index, coordinates)


if __name__ == "__main__":
    main()
