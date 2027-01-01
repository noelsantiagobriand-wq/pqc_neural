"""Chosen-input topology recovery with an active neural background.

The target is neuron 127, so its update is last in _apply_neuron_layer.
All other neurons have random, non-degenerate incoming connections and are
updated normally. Their resulting neuron vector is therefore the input seen
by the target. We exhaustively recover the target's four source addresses.

A second experiment applies the real 12-round state-dependent rewiring after
each query and measures how much the target's source set changes. This tests
whether the fixed-topology recovery model remains valid across rewiring; it
does not claim to recover the evolving topology.
"""
from __future__ import annotations

import itertools
import random

import numpy as np

from pqc_neural.sponge_v3 import (
    NEURONS, DEGREE, REWIRE_ROUNDS, _apply_neuron_layer, _rewire, _source,
)

TARGET = NEURONS - 1
QUERIES = 32
CHUNK = 250_000
SEED = 0xAC71_7E


def source_set(topology):
    return tuple(sorted({_source(topology, TARGET, slot)
                         for slot in range(DEGREE)}))


def make_topology(rng, hidden):
    topology = 0
    for target in range(NEURONS):
        for slot in range(DEGREE):
            if target == TARGET:
                source = hidden[slot]
            else:
                # Avoid self-connections; all background rows are active.
                source = rng.randrange(NEURONS - 1)
                if source >= target:
                    source += 1
            index = target * DEGREE + slot
            topology |= source << (7 * index)
    return topology


def main():
    rng = random.Random(SEED)
    hidden = tuple(sorted(rng.sample(range(TARGET), DEGREE)))
    topology = make_topology(rng, hidden)
    vectors = [rng.getrandbits(NEURONS) for _ in range(QUERIES)]

    # Disable only the target row while evaluating the background. Since the
    # target is processed last, this gives the exact neuron vector immediately
    # before its four-source update, with every other neuron fully active.
    background_topology = topology
    for slot in range(DEGREE):
        index = TARGET * DEGREE + slot
        background_topology &= ~(((1 << 7) - 1) << (7 * index))
        background_topology |= TARGET << (7 * index)

    pre_target = []
    post_layer = []
    observed = []
    for neurons in vectors:
        before = _apply_neuron_layer(neurons, background_topology)
        after = _apply_neuron_layer(neurons, topology)
        pre_target.append(before)
        post_layer.append(after)
        # The target bit already contains its input value. The observable
        # connection contribution is the XOR difference, as in the isolated
        # recovery experiment—not the absolute output bit.
        observed.append(((after ^ before) >> TARGET) & 1)

    wanted = sum(int(bit) << i for i, bit in enumerate(observed))
    neuron_bits = np.asarray(
        [[(state >> address) & 1 for address in range(NEURONS)]
         for state in pre_target],
        dtype=np.uint8,
    )

    matches = []
    tested = 0
    batch = []
    for combo in itertools.combinations(range(TARGET), DEGREE):
        batch.append(combo)
        if len(batch) == CHUNK:
            tested += scan(batch, neuron_bits, wanted, matches)
            batch.clear()
    if batch:
        tested += scan(batch, neuron_bits, wanted, matches)

    print("ACTIVE_BACKGROUND_CHOSEN_INPUT_TOPOLOGY_RECOVERY")
    print(f"TARGET={TARGET} DEGREE={DEGREE} QUERIES={QUERIES} CANDIDATES={tested}")
    print(f"OBSERVATION_SIGNATURE=0x{wanted:08x}")
    print(f"MATCH_COUNT={len(matches)}")
    print(f"TRUE_SOURCE_SET_RECOVERED={hidden in matches}")
    print(f"TRUE_SOURCE_SET={hidden}")
    print(f"RECOVERED_SOURCE_SETS={matches[:8]}")
    print("BACKGROUND_ROWS=127_RANDOM_ACTIVE_ROWS")
    print("BACKGROUND_MODEL=KNOWN_TO_ATTACKER_FOR_THIS_COMPONENT_ATTACK")

    # In the real outer round, rewiring consumes the post-neuron-layer state.
    # Use that state here, not the pre-target vector.
    overlaps = []
    exact = 0
    for after in post_layer:
        rewired = _rewire(topology, after)
        current = source_set(rewired)
        overlap = len(set(hidden) & set(current)) / DEGREE
        overlaps.append(overlap)
        exact += (set(current) == set(hidden))
    print(f"REWIRE_ROUNDS={REWIRE_ROUNDS}")
    print(f"POST_REWIRE_MEAN_SOURCE_SET_OVERLAP={sum(overlaps)/len(overlaps):.4f}")
    print(f"POST_REWIRE_EXACT_SET_RETENTION={exact}/{QUERIES}")
    print("EVOLVING_TOPOLOGY_RECOVERY=NOT_ATTEMPTED; FIXED-SET MODEL IS NOT VALID AFTER REWIRING")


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
