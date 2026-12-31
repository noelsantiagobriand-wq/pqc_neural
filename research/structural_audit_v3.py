"""Deterministic structural audit of the v3.1 Feistel round function.

This is a characterization tool, not a cryptanalytic proof. It reports exact
local Boolean-function properties and sampled full-rewiring differential data.
"""
from __future__ import annotations

import itertools
import random

from pqc_neural.sponge_v3 import (
    _feistel_f, _rewire, _round_constant, _MASK_HALF,
    _HALF_BITS, REWIRE_ROUNDS, NEURONS,
)


def core(a, b, c, d):
    return a ^ d ^ (b & c) ^ (a & d) ^ (c & d)


def walsh_spectrum():
    values = []
    for bits in itertools.product((0, 1), repeat=4):
        values.append(core(*bits))
    spectrum = []
    for mask in range(16):
        total = 0
        for x, value in enumerate(values):
            parity = (mask & x).bit_count() & 1
            total += 1 if value == parity else -1
        spectrum.append(total)
    return values, spectrum


def check_round_offsets():
    rows = []
    for r in range(REWIRE_ROUNDS):
        shifts = (
            (17 + 11 * r) % _HALF_BITS,
            (43 + 7 * r) % _HALF_BITS,
            (91 + 13 * r) % _HALF_BITS,
            (137 + 17 * r) % _HALF_BITS,
        )
        rows.append(shifts)
    return rows


def sampled_rewire_differentials(samples=12, flips_per_sample=16):
    rng = random.Random(20261231)
    distances = []
    for _ in range(samples):
        topology = rng.getrandbits(2 * _HALF_BITS)
        neurons = rng.getrandbits(NEURONS)
        baseline = _rewire(topology, neurons)
        positions = rng.sample(range(2 * _HALF_BITS), flips_per_sample)
        for position in positions:
            changed = _rewire(topology ^ (1 << position), neurons)
            distances.append((baseline ^ changed).bit_count())
    return distances


def main():
    values, spectrum = walsh_spectrum()
    ones = sum(values)
    offsets = check_round_offsets()
    distances = sampled_rewire_differentials()
    print("LOCAL_CORE_ONES={}/16".format(ones))
    print("LOCAL_CORE_WALSH={}".format(",".join(map(str, spectrum))))
    print("LOCAL_CORE_MAX_ABS_WALSH={}".format(max(map(abs, spectrum))))
    print("ALL_ROUND_OFFSETS_DISTINCT={}".format(
        all(len(set(row)) == 4 for row in offsets)))
    print("ROUND_OFFSETS={}".format(offsets))
    print("REWIRE_DIFFERENTIAL_SAMPLES={}".format(len(distances)))
    print("REWIRE_DIFFERENTIAL_MEAN={:.3f}/{}".format(
        sum(distances) / len(distances), 2 * _HALF_BITS))
    print("REWIRE_DIFFERENTIAL_RANGE={}..{}".format(
        min(distances), max(distances)))


if __name__ == "__main__":
    main()
