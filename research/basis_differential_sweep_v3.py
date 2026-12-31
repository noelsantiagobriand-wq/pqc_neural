"""Exhaustive single-bit differential screening over all 3712 input bits.

One random base state is tested against every basis-vector input difference.
The weakest 16 differences are then re-evaluated over additional random bases.
This is a search heuristic, not a complete differential attack.
"""
from __future__ import annotations

import random
from pqc_neural.sponge_v3 import STATE_BITS, _permute_int

TOP_K = 16
CONFIRM_BASES = 8


def main():
    rng = random.Random(0xD1FF3E71)
    base = rng.getrandbits(STATE_BITS)
    base_output = _permute_int(base)
    weights = []
    for bit in range(STATE_BITS):
        output_delta = base_output ^ _permute_int(base ^ (1 << bit))
        weights.append((output_delta.bit_count(), bit))

    weights.sort()
    print("BASIS_DIFFERENCES_TESTED={}".format(STATE_BITS))
    print("SINGLE_BASE_WEIGHT_MIN={}".format(weights[0][0]))
    print("SINGLE_BASE_WEIGHT_MAX={}".format(weights[-1][0]))
    print("SINGLE_BASE_WEIGHT_MEAN={:.4f}".format(
        sum(weight for weight, _ in weights) / STATE_BITS))
    print("LOWEST_16_BASE_DIFFERENCES={}".format(weights[:TOP_K]))

    selected = [bit for _, bit in weights[:TOP_K]]
    confirmation = {bit: [] for bit in selected}
    for sample in range(CONFIRM_BASES):
        state = rng.getrandbits(STATE_BITS)
        output = _permute_int(state)
        for bit in selected:
            delta = output ^ _permute_int(state ^ (1 << bit))
            confirmation[bit].append(delta.bit_count())

    for bit in selected:
        values = confirmation[bit]
        print("CONFIRM bit={} weights={} mean={:.2f}".format(
            bit, values, sum(values) / len(values)))


if __name__ == "__main__":
    main()
