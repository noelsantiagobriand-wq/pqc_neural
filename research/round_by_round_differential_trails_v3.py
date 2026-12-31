"""Round-by-round differential trail screening for the v3.1 Feistel rewiring.

For fixed related neuron tweaks, follow chosen topology XOR differences through
all 12 Feistel rounds. Record exact-difference collisions, Hamming weights,
and active 128-bit blocks. This is a screening experiment, not a complete DDT
or a security proof.
"""
from __future__ import annotations

from collections import Counter
import random

from pqc_neural.sponge_v3 import (
    NEURONS, _HALF_BITS, _feistel_f,
)

BLOCKS = _HALF_BITS // NEURONS
SAMPLES = 256
ROUNDS = 12


def step(left: int, right: int, neurons: int, round_index: int):
    return right, left ^ _feistel_f(right, neurons, round_index)


def active_blocks(diff: int) -> int:
    mask = (1 << NEURONS) - 1
    return sum(
        1 for i in range(2 * BLOCKS)
        if ((diff >> (i * NEURONS)) & mask) != 0
    )


def chosen_deltas():
    h = _HALF_BITS
    return {
        "left_bit_0": 1,
        "left_bit_middle": 1 << (h // 2),
        "left_bit_last": 1 << (h - 1),
        "right_bit_0": 1 << h,
        "right_bit_middle": 1 << (h + h // 2),
        "right_bit_last": 1 << (2 * h - 1),
        "left_periodic_bit_0": sum(1 << (i * NEURONS) for i in range(BLOCKS)),
        "right_periodic_bit_0": sum(
            1 << (h + i * NEURONS) for i in range(BLOCKS)
        ),
    }


def run_family(name: str, delta: int, rng: random.Random):
    per_round_weights = [[] for _ in range(ROUNDS)]
    per_round_active = [[] for _ in range(ROUNDS)]
    per_round_counts = [Counter() for _ in range(ROUNDS)]

    for _ in range(SAMPLES):
        neurons = rng.getrandbits(NEURONS)
        left = rng.getrandbits(_HALF_BITS)
        right = rng.getrandbits(_HALF_BITS)
        other_left = left ^ (delta & ((1 << _HALF_BITS) - 1))
        other_right = right ^ (delta >> _HALF_BITS)

        for r in range(ROUNDS):
            left, right = step(left, right, neurons, r)
            other_left, other_right = step(
                other_left, other_right, neurons, r
            )
            diff = (left ^ other_left) | (
                (right ^ other_right) << _HALF_BITS
            )
            per_round_weights[r].append(diff.bit_count())
            per_round_active[r].append(active_blocks(diff))
            per_round_counts[r][diff] += 1

    print(f"DIFFERENTIAL_FAMILY={name} samples={SAMPLES}")
    for r in range(ROUNDS):
        weights = per_round_weights[r]
        active = per_round_active[r]
        counts = per_round_counts[r]
        print(
            f"  round={r + 1:02d} "
            f"mean_weight={sum(weights) / SAMPLES:.2f}/"
            f"{2 * _HALF_BITS} "
            f"weight_range={min(weights)}..{max(weights)} "
            f"mean_active_128_blocks={sum(active) / SAMPLES:.2f}/"
            f"{2 * BLOCKS} "
            f"distinct_exact_differences={len(counts)}/{SAMPLES} "
            f"max_exact_trail_count={max(counts.values())}/{SAMPLES}"
        )


def main():
    rng = random.Random(0xD1FF3E71)
    print("ROUND_BY_ROUND_DIFFERENTIAL_TRAIL_SCREEN")
    print(
        f"ROUNDS={ROUNDS} HALF_BITS={_HALF_BITS} "
        f"TOTAL_BITS={2 * _HALF_BITS} SAMPLES_PER_FAMILY={SAMPLES}"
    )
    print(
        "REFERENCE: random 3584-bit differences have expected Hamming "
        "weight 1792 and almost surely no exact collisions at this sample size."
    )
    for name, delta in chosen_deltas().items():
        run_family(name, delta, rng)


if __name__ == "__main__":
    main()
