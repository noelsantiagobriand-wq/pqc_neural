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
SEED = 0xA1GEBRA if False else 0xA1E6B2A


def parity_pair(bits: np.ndarray) -> np.ndarray:
    # XOR of all six pairwise ANDs: C(weight, 2) mod 2.
    weight = bits.sum(axis=1)
    return ((weight == 2) | (weight == 3))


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
    addresses = np.arange(TARGET, dtype=np.uint8)

    # Exhaustively evaluate all unordered 4-address sets in vectorized chunks.
    batch = []
    for combo in itertools.combinations(range(TARGET), DEGREE):
        batch.append(combo)
        if len(batch) == CHUNK:
            tested += scan(batch, vectors, wanted, matches)
            batch.clear()
    if batch:
        tested += scan(batch, vectors, wanted, matches)

    print("CHOSEN_INPUT_LOCAL_TOPOLOGY_RECOVERY")
    print(f"TARGET={TARGET} ADDRESS_SPACE={TARGET} DEGREE={DEGREE} "
          f"QUERIES={QUERIES} CANDIDATES={tested}")
    print(f"OBSERVATION_SIGNATURE=0x{wanted:04x}")
    print(f"MATCH_COUNT={len(matches)}")
    print(f"TRUE_SOURCE_SET_RECOVERED={hidden in matches}")
    print(f"RECOVERED_SOURCE_SETS={matches[:8]}")
    print("SCOPE=ISOLATED_SINGLE_NEURON_COMPONENT_NOT_FULL_PERMUTATION_RECOVERY")


def scan(batch, vectors, wanted, matches):
    c = np.asarray(batch, dtype=np.uint8)
    signature = np.zeros(len(c), dtype=np.uint32)
    for q, neuron_state in enumerate(vectors):
        b0 = (neuron_state >> c[:, 0]) & 1
        b1 = (neuron_state >> c[:, 1]) & 1
        b2 = (neuron_state >> c[:, 2]) & 1
        b3 = (neuron_state >> c[:, 3]) & 1
        weight = b0 + b1 + b2 + b3
        bit = ((weight == 2) | (weight == 3)).astype(np.uint32)
        signature |= bit << q
    selected = c[signature == wanted]
    matches.extend(tuple(int(x) for x in row) for row in selected)
    return len(c)


if __name__ == "__main__":
    main()
