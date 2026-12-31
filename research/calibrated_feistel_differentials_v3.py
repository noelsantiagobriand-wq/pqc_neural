"""Calibrated differential comparison for the 12-round v3.1 Feistel rewiring.

Compares the real state-tweaked Feistel differential propagation with an
ideal-Feistel null model whose round function has independent uniform
differential outputs whenever the right-half inputs differ.

This is a statistical diagnostic, not a cryptographic security proof.
"""
from __future__ import annotations

import math
import random
from statistics import mean, stdev

from pqc_neural.sponge_v3 import NEURONS, _HALF_BITS, _feistel_f

ROUNDS = 12
SAMPLES = 4096
WIDTH = 2 * _HALF_BITS
MASK = (1 << _HALF_BITS) - 1


def actual_step(left: int, right: int, neurons: int, round_index: int):
    return right, (left ^ _feistel_f(right, neurons, round_index)) & MASK


def ideal_difference_step(dl: int, dr: int, rng: random.Random):
    # For an ideal random round function, F(x) XOR F(x') is uniform when x != x'.
    df = rng.getrandbits(_HALF_BITS) if dr else 0
    return dr, (dl ^ df) & MASK


def chosen_deltas():
    h = _HALF_BITS
    blocks = h // NEURONS
    return {
        "left_bit_0": 1,
        "left_bit_middle": 1 << (h // 2),
        "left_bit_last": 1 << (h - 1),
        "right_bit_0": 1 << h,
        "right_bit_middle": 1 << (h + h // 2),
        "right_bit_last": 1 << (2 * h - 1),
        "left_periodic_bit_0": sum(1 << (i * NEURONS) for i in range(blocks)),
        "right_periodic_bit_0": sum(1 << (h + i * NEURONS) for i in range(blocks)),
    }


def stats(values):
    avg = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.0
    sem = sd / math.sqrt(len(values))
    return avg, sd, sem


def run_family(name: str, delta: int, rng: random.Random):
    actual = [[] for _ in range(ROUNDS)]
    ideal = [[] for _ in range(ROUNDS)]
    dl0 = delta & MASK
    dr0 = (delta >> _HALF_BITS) & MASK

    for _ in range(SAMPLES):
        neurons = rng.getrandbits(NEURONS)
        left = rng.getrandbits(_HALF_BITS)
        right = rng.getrandbits(_HALF_BITS)
        other_left = left ^ dl0
        other_right = right ^ dr0

        dl, dr = dl0, dr0
        for r in range(ROUNDS):
            left, right = actual_step(left, right, neurons, r)
            other_left, other_right = actual_step(
                other_left, other_right, neurons, r
            )
            dl, dr = left ^ other_left, right ^ other_right
            actual[r].append(dl.bit_count() + dr.bit_count())

            dl, dr = ideal_difference_step(
                (delta & MASK) if r == 0 else ideal_dl,
                (delta >> _HALF_BITS) if r == 0 else ideal_dr,
                rng,
            )
            ideal_dl, ideal_dr = dl, dr
            ideal[r].append(dl.bit_count() + dr.bit_count())

    print(f"FAMILY={name} samples={SAMPLES}")
    for r in range(ROUNDS):
        am, asd, asem = stats(actual[r])
        im, isd, isem = stats(ideal[r])
        denom = math.sqrt(asem * asem + isem * isem)
        z = (am - im) / denom if denom else 0.0
        print(
            f"  round={r + 1:02d} actual_mean={am:.2f} actual_sd={asd:.2f} "
            f"ideal_mean={im:.2f} ideal_sd={isd:.2f} "
            f"mean_gap={am - im:+.2f} combined_se_z={z:+.2f}"
        )


def main():
    rng = random.Random(0xCA1B4A7E)
    print("CALIBRATED_FEISTEL_DIFFERENTIAL_COMPARISON")
    print(
        f"ROUNDS={ROUNDS} HALF_BITS={_HALF_BITS} TOTAL_BITS={WIDTH} "
        f"SAMPLES_PER_FAMILY={SAMPLES}"
    )
    print(
        "NULL=ideal Feistel: each round uses an independent uniform "
        "F(x)^F(x') when the right inputs differ; zero otherwise."
    )
    print("z is a descriptive mean-gap / combined-standard-error statistic.")
    for name, delta in chosen_deltas().items():
        run_family(name, delta, rng)


if __name__ == "__main__":
    main()
