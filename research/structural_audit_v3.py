"""Deterministic structural audit of the v3.1 Feistel round function.

This is a characterization tool, not a cryptanalytic proof. It reports exact
local Boolean-function properties and sampled full-rewiring differential data.
"""
from __future__ import annotations

import itertools
import random

from pqc_neural.sponge_v3 import (
    _feistel_f, _rewire, _round_constant, _MASK_HALF, _MASK_NEURONS,
    _HALF_BITS, REWIRE_ROUNDS, NEURONS, STATE_BITS, ROUNDS,
    _apply_neuron_layer,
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


def differential_round_profiles(samples=64, flips_per_half=64):
    rng = random.Random(20261231)
    profiles = {
        "left_input": [[[], []] for _ in range(REWIRE_ROUNDS)],
        "right_input": [[[], []] for _ in range(REWIRE_ROUNDS)],
    }
    for _ in range(samples):
        topology = rng.getrandbits(2 * _HALF_BITS)
        neurons = rng.getrandbits(NEURONS)
        base_left = topology & _MASK_HALF
        base_right = (topology >> _HALF_BITS) & _MASK_HALF
        base = (base_left, base_right)
        positions = {
            "left_input": rng.sample(range(_HALF_BITS), flips_per_half),
            "right_input": rng.sample(range(_HALF_BITS, 2 * _HALF_BITS), flips_per_half),
        }
        for category, selected in positions.items():
            for position in selected:
                changed_state = topology ^ (1 << position)
                changed = (
                    changed_state & _MASK_HALF,
                    (changed_state >> _HALF_BITS) & _MASK_HALF,
                )
                l0, r0 = base
                l1, r1 = changed
                for round_index in range(REWIRE_ROUNDS):
                    l0, r0 = r0, (l0 ^ _feistel_f(r0, neurons, round_index)) & _MASK_HALF
                    l1, r1 = r1, (l1 ^ _feistel_f(r1, neurons, round_index)) & _MASK_HALF
                    profiles[category][round_index][0].append((l0 ^ l1).bit_count())
                    profiles[category][round_index][1].append((r0 ^ r1).bit_count())
    return profiles


def advance_outer_round(state, round_index):
    neurons = state & _MASK_NEURONS
    topology = state >> NEURONS
    neurons ^= _round_constant(round_index) & _MASK_NEURONS
    neurons = _apply_neuron_layer(neurons, topology)
    topology = _rewire(topology, neurons)
    return neurons | (topology << NEURONS)


def full_permutation_round_profiles(samples=4, flips_per_class=32):
    rng = random.Random(20270101)
    profiles = {
        "neuron": [[] for _ in range(ROUNDS)],
        "topology": [[] for _ in range(ROUNDS)],
    }
    for _ in range(samples):
        state = rng.getrandbits(STATE_BITS)
        base_path = [state]
        for round_index in range(ROUNDS):
            base_path.append(advance_outer_round(base_path[-1], round_index))
        for category, start, stop in (
            ("neuron", 0, NEURONS),
            ("topology", NEURONS, STATE_BITS),
        ):
            for position in rng.sample(range(start, stop), flips_per_class):
                changed = state ^ (1 << position)
                for round_index in range(ROUNDS):
                    changed = advance_outer_round(changed, round_index)
                    profiles[category][round_index].append(
                        (base_path[round_index + 1] ^ changed).bit_count())
    return profiles


def main():
    values, spectrum = walsh_spectrum()
    ones = sum(values)
    offsets = check_round_offsets()
    profiles = differential_round_profiles()
    full_profiles = full_permutation_round_profiles()
    print("LOCAL_CORE_ONES={}/16".format(ones))
    print("LOCAL_CORE_WALSH={}".format(",".join(map(str, spectrum))))
    print("LOCAL_CORE_MAX_ABS_WALSH={}".format(max(map(abs, spectrum))))
    print("ALL_ROUND_OFFSETS_DISTINCT={}".format(
        all(len(set(row)) == 4 for row in offsets)))
    print("ROUND_OFFSETS={}".format(offsets))
    for category, rounds in profiles.items():
        print("DIFFERENTIAL_PROFILE={}".format(category))
        for index, (left_values, right_values) in enumerate(rounds, 1):
            left_mean = sum(left_values) / len(left_values)
            right_mean = sum(right_values) / len(right_values)
            print("  round={} left_mean={:.2f} right_mean={:.2f} total_mean={:.2f}".format(
                index, left_mean, right_mean, left_mean + right_mean))
    for category, rounds in full_profiles.items():
        print("FULL_PERMUTATION_ROUND_PROFILE={}".format(category))
        for index, distances in enumerate(rounds, 1):
            mean = sum(distances) / len(distances)
            print("  outer_round={} samples={} mean={:.2f}/{} range={}..{}".format(
                index, len(distances), mean, STATE_BITS,
                min(distances), max(distances)))


if __name__ == "__main__":
    main()
