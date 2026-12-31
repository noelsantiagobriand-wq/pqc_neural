"""Chosen-structure differential probes for the 12-round topology Feistel.

Three related-difference families are tested:
1. Flip one neuron bit while keeping topology fixed (related tweak).
2. Flip a 128-bit pattern repeated across all 14 blocks of the left half.
3. Flip the same class of repeated pattern in the right half.

The latter two target the exact 128-periodic tweak structure. This is a
statistical attack-screening experiment, not a proof or a complete DDT.
"""
from __future__ import annotations

import math
import random

from pqc_neural.sponge_v3 import (
    NEURONS, _HALF_BITS, _MASK_HALF, _rewire,
)

BLOCKS = _HALF_BITS // NEURONS
SAMPLES_PER_NEURON_BIT = 32
SAMPLES_PER_PERIODIC_DELTA = 24
COORDINATES = 128


def periodic_delta(bit):
    value = 0
    for block in range(BLOCKS):
        value |= 1 << (block * NEURONS + bit)
    return value


def periodic_blocks(value, half_offset=0):
    block_mask = (1 << NEURONS) - 1
    blocks = [
        (value >> (half_offset + block * NEURONS)) & block_mask
        for block in range(BLOCKS)
    ]
    return len(set(blocks)) == 1


def selected_positions(width):
    return [
        (i * (width - 1)) // (COORDINATES - 1)
        for i in range(COORDINATES)
    ]


def summarize(label, rows, width):
    positions = selected_positions(width)
    counts = [0] * width
    columns = [0] * len(positions)
    weights = []
    periodic_low = 0
    periodic_high = 0
    sample_count = 0

    for sample_count, diff in enumerate(rows, start=1):
        weights.append(diff.bit_count())
        bits = diff
        while bits:
            lowest = bits & -bits
            counts[lowest.bit_length() - 1] += 1
            bits ^= lowest
        for j, position in enumerate(positions):
            if (diff >> position) & 1:
                columns[j] |= 1 << (sample_count - 1)
        if width == 2 * _HALF_BITS:
            if periodic_blocks(diff, 0):
                periodic_low += 1
            if periodic_blocks(diff, _HALF_BITS):
                periodic_high += 1

    max_bias = max(abs(count / sample_count - 0.5) for count in counts)
    max_phi = 0.0
    max_pair = None
    for i in range(len(columns)):
        left = columns[i]
        n_left = left.bit_count()
        for j in range(i + 1, len(columns)):
            right = columns[j]
            n_right = right.bit_count()
            n11 = (left & right).bit_count()
            denom = math.sqrt(
                n_left * (sample_count - n_left) *
                n_right * (sample_count - n_right)
            )
            if denom == 0:
                continue
            phi = (sample_count * n11 - n_left * n_right) / denom
            if abs(phi) > max_phi:
                max_phi = abs(phi)
                max_pair = (positions[i], positions[j], phi)

    mean = sum(weights) / len(weights)
    print(
        f"{label}: samples={len(weights)} width={width} "
        f"mean_weight={mean:.2f} expected_random={width/2:.1f} "
        f"range={min(weights)}..{max(weights)} "
        f"max_bit_bias={max_bias:.5f} max_pair_phi={max_phi:.5f} "
        f"pair={max_pair}"
    )
    if width == 2 * _HALF_BITS:
        print(
            f"{label}: output_low_half_128_periodic="
            f"{periodic_low}/{len(weights)} "
            f"output_high_half_128_periodic={periodic_high}/{len(weights)}"
        )


def main():
    rng = random.Random(0x128F31E1)

    def related_tweak_rows():
        for neuron_bit in range(NEURONS):
            delta = 1 << neuron_bit
            for _ in range(SAMPLES_PER_NEURON_BIT):
                topology = rng.getrandbits(2 * _HALF_BITS)
                neurons = rng.getrandbits(NEURONS)
                yield (
                    _rewire(topology, neurons) ^
                    _rewire(topology, neurons ^ delta)
                )

    def periodic_rows(half):
        for bit in range(NEURONS):
            delta = periodic_delta(bit) << (half * _HALF_BITS)
            for _ in range(SAMPLES_PER_PERIODIC_DELTA):
                topology = rng.getrandbits(2 * _HALF_BITS)
                neurons = rng.getrandbits(NEURONS)
                yield _rewire(topology, neurons) ^ _rewire(
                    topology ^ delta, neurons
                )

    tweak_count = NEURONS * SAMPLES_PER_NEURON_BIT
    periodic_count = NEURONS * SAMPLES_PER_PERIODIC_DELTA
    print("TARGETED_FEISTEL_DIFFERENTIAL_AUDIT")
    print(f"ROUNDS=12 HALF_BITS={_HALF_BITS} PERIOD_BLOCKS={BLOCKS}")
    print(f"NEURON_TWEAK_SAMPLES={tweak_count}")
    print(f"PERIODIC_TOPOLOGY_SAMPLES_PER_HALF={periodic_count}")
    summarize("RELATED_NEURON_TWEAK", related_tweak_rows(), 2 * _HALF_BITS)
    summarize("PERIODIC_INPUT_LEFT_HALF", periodic_rows(0), 2 * _HALF_BITS)
    summarize("PERIODIC_INPUT_RIGHT_HALF", periodic_rows(1), 2 * _HALF_BITS)


if __name__ == "__main__":
    main()
