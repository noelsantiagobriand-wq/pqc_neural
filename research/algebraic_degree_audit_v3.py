"""Restricted-subspace algebraic-degree audit for the full v3.1 permutation.

For each of two 8-dimensional affine input subspaces, exhaustively evaluates
all 256 inputs and computes ANF degrees of every output coordinate. This is
not the global algebraic degree of the 3712-variable permutation.
"""
from __future__ import annotations

import math
import random

from pqc_neural.sponge_v3 import STATE_BITS, NEURONS, _permute_int


VARIABLES = 8
ASSIGNMENTS = 1 << VARIABLES


def restricted_degree_profile(base_state, positions):
    outputs = []
    for assignment in range(ASSIGNMENTS):
        state = base_state
        for variable, position in enumerate(positions):
            if (assignment >> variable) & 1:
                state ^= 1 << position
        outputs.append(_permute_int(state))

    histogram = [0] * (VARIABLES + 1)
    degrees = []
    for output_bit in range(STATE_BITS):
        coefficients = [(outputs[x] >> output_bit) & 1
                        for x in range(ASSIGNMENTS)]
        for variable in range(VARIABLES):
            flag = 1 << variable
            for mask in range(ASSIGNMENTS):
                if mask & flag:
                    coefficients[mask] ^= coefficients[mask ^ flag]
        degree = max(
            (mask.bit_count() for mask, coefficient in enumerate(coefficients)
             if coefficient),
            default=0,
        )
        histogram[degree] += 1
        degrees.append(degree)
    return histogram, sum(degrees) / len(degrees), min(degrees), max(degrees)


def main():
    rng = random.Random(20261231)
    base = rng.getrandbits(STATE_BITS)
    neuron_positions = rng.sample(range(NEURONS), VARIABLES)
    topology_positions = rng.sample(range(NEURONS, STATE_BITS), VARIABLES)

    for label, positions in (
        ("neuron_subspace", neuron_positions),
        ("topology_subspace", topology_positions),
    ):
        histogram, mean, minimum, maximum = restricted_degree_profile(base, positions)
        print("ALGEBRAIC_DEGREE_PROFILE={} variables={} output_bits={}".format(
            label, VARIABLES, STATE_BITS))
        print("  input_positions={}".format(positions))
        print("  degree_histogram={}".format(histogram))
        print("  mean_degree={:.4f} min={} max={}".format(mean, minimum, maximum))

    expected_degree8 = 0.5
    expected_degree7 = 0.5 * (1 - 2 ** -math.comb(8, 7))
    print("RANDOM_BOOLEAN_FUNCTION_REFERENCE degree8={:.6f} degree7={:.6f}".format(
        expected_degree8, expected_degree7))


if __name__ == "__main__":
    main()
