"""Chosen-input algebraic recovery of one neuron's hidden source set.

This is deliberately a component-level attack: all non-target neurons are
configured as inert, and target 127 has four fixed, hidden source addresses.
Chosen neuron vectors expose the target's Boolean update. The attack exhausts
all C(127,4) unordered source sets and checks whether the observations uniquely
identify the set. It is NOT a full sponge or full-permutation state recovery.
"""
from __future__ import annotations

import itertools
import random

import numpy as np

from pqc_neural.sponge_v3 import NEURONS, DEGREE, _apply_neuron_layer

TARGET = NEURONS - 1
QUERIES = 16
CHUNK = 250_000
SEED = 0xA1E6B2A


def main():
    rng = random.Random(SEED)
    hidden = tuple(sorted(rng.sample(range(TARGET), DEGREE)))
    vectors = [rng.getrandbits(NEURONS) for _ in range(QUERIES)]

    # Make every other target inert. Only target 127 has the unknown four
    # source addresses, so its output bit is the isolated local component.
    topology = 0
    for target in range(NEURONS):
        for slot in range(DEGREE):
            source = target
            if target == TARGET:
                source = hidden[slot]
            index = target * DEGREE + slot
            topology |= source << (7 * index)

    observed = []
    for neurons in vectors:
        out = _apply_neuron_layer(neurons, topology)
        observed.append(((out ^ neurons) >> TARGET) & 1)

    wanted = sum(int(bit) << i for i, bit in enumerate(observed))
    matches = []
    tested = 0

    # Convert Python's 128-bit neuron states to a small byte matrix once.
    # NumPy then indexes this matrix using candidate source-address arrays;
    # it never has to convert a 128-bit Python integer to a C long.
    neuron_bits = np.asarray(
        [[(state >> address) & 1 for address in range(NEURONS)]
         for state in vectors],
        dtype=np.uint8,
    )

    # Exhaustively evaluate all unordered 4-address sets in vectorized chunks.
    batch = []
    for combo in itertools.combinations(range(TARGET), DEGREE):
        batch.append(combo)
        if len(batch) == CHUNK:
            tested += scan(batch, neuron_bits, wanted, matches)
            batch.clear()
    if batch:
        tested += scan(batch, neuron_bits, wanted, matches)

    print("CHOSEN_INPUT_LOCAL_TOPOLOGY_RECOVERY")
    print(f"TARGET={TARGET} ADDRESS_SPACE={TARGET} DEGREE={DEGREE} "
          f"QUERIES={QUERIES} CANDIDATES={tested}")
    print(f"OBSERVATION_SIGNATURE=0x{wanted:04x}")
    print(f"MATCH_COUNT={len(matches)}")
    print(f"TRUE_SOURCE_SET_RECOVERED={hidden in matches}")
    print(f"RECOVERED_SOURCE_SETS={matches[:8]}")
    print("SCOPE=ISOLATED_SINGLE_NEURON_COMPONENT_NOT_FULL_PERMUTATION_RECOVERY")


def scan(batch, neuron_bits, wanted, matches):
    candidates = np.asarray(batch, dtype=np.uint8)
    signature = np.zeros(len(candidates), dtype=np.uint32)

    for query in range(neuron_bits.shape[0]):
        selected_bits = neuron_bits[query, candidates]
        weight = selected_bits.sum(axis=1)
        # The six sequential Toffoli controls toggle the target by
        # C(weight, 2) mod 2: one for weights 2 or 3, zero otherwise.
        bit = ((weight == 2) | (weight == 3)).astype(np.uint32)
        signature |= bit << query

    selected = candidates[signature == wanted]
    matches.extend(tuple(int(x) for x in row) for row in selected)
    return len(candidates)


if __name__ == "__main__":
    main()
