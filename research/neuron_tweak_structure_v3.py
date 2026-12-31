"""Exact audit of the repeated 128-bit neuron tweak in each Feistel round.

For fixed R, compare F(R,n) with F(R,0). Since the only neuron-dependent
term is ROTL(repeat14(n), shift), the difference must be a 128-periodic
word. This script checks the exact algebraic consequence and reports the
per-bit influence support. It is a structural characterization, not an
attack on the complete 24-round permutation.
"""
from __future__ import annotations

import random

from pqc_neural.sponge_v3 import (
    NEURONS, _HALF_BITS, _MASK_HALF, _feistel_f, _neuron_tweak, _rotl,
    REWIRE_ROUNDS,
)


def is_period_128(value):
    block = value & ((1 << NEURONS) - 1)
    repeated = 0
    for i in range(_HALF_BITS // NEURONS):
        repeated |= block << (i * NEURONS)
    return value == repeated


def main():
    rng = random.Random(20261231)
    samples = 32
    checked = 0
    worst_support = 0
    support_histogram = {}
    for r in range(REWIRE_ROUNDS):
        shift = 19 + 23 * r
        for _ in range(samples):
            right = rng.getrandbits(_HALF_BITS)
            neurons = rng.getrandbits(NEURONS)
            delta = rng.randrange(NEURONS)
            changed = neurons ^ (1 << delta)
            output_delta = (
                _feistel_f(right, neurons, r) ^
                _feistel_f(right, changed, r)
            )
            if not is_period_128(output_delta):
                raise AssertionError(
                    "neuron-tweak difference lost 128-bit periodicity"
                )
            expected = _rotl(_neuron_tweak(1 << delta), shift)
            if output_delta != expected:
                raise AssertionError("tweak differential is not exact")
            support = output_delta.bit_count()
            support_histogram[support] = support_histogram.get(support, 0) + 1
            worst_support = max(worst_support, support)
            checked += 1

    print("EXACT_TWEAK_DIFFERENTIAL_CHECKS={}".format(checked))
    print("PERIODICITY=128 bits across 1792-bit Feistel half: verified")
    print("SINGLE_NEURON_BIT_SUPPORT={} bits per Feistel round".format(
        sorted(support_histogram)))
    print("REPETITION_FACTOR={}".format(_HALF_BITS // NEURONS))
    print("ROUND_SHIFTS={}".format([19 + 23*r for r in range(REWIRE_ROUNDS)]))
    print("INTERPRETATION=one neuron-bit difference enters F through exactly 14 repeated positions")


if __name__ == "__main__":
    main()
