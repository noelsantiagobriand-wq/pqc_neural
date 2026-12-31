"""Structural audit of the sequential Toffoli neuron layer in v3.1."""
from __future__ import annotations

import random

from pqc_neural.sponge_v3 import (
    NEURONS, DEGREE, EDGE_COUNT, ADDRESS_BITS, TOPOLOGY_BITS,
    _apply_neuron_layer, _source,
)


def make_repeated_source_topology():
    topology = 0
    for target in range(NEURONS):
        source = (target + 1) % NEURONS
        for slot in range(DEGREE):
            index = target * DEGREE + slot
            topology |= source << (index * ADDRESS_BITS)
    return topology


def source_statistics(topology):
    duplicate_targets = 0
    self_edges = 0
    distinct_total = 0
    for target in range(NEURONS):
        addresses = [_source(topology, target, slot) for slot in range(DEGREE)]
        distinct_total += len(set(addresses))
        self_edges += sum(address == target for address in addresses)
        duplicate_targets += len(set(addresses)) < DEGREE
    return duplicate_targets, self_edges, distinct_total / NEURONS


def differential_sample(samples=32, bases_per_topology=8, flips_per_base=16):
    rng = random.Random(20261231)
    distances = []
    for _ in range(samples):
        topology = rng.getrandbits(TOPOLOGY_BITS)
        for _ in range(bases_per_topology):
            neurons = rng.getrandbits(NEURONS)
            baseline = _apply_neuron_layer(neurons, topology)
            for position in rng.sample(range(NEURONS), flips_per_base):
                changed = _apply_neuron_layer(neurons ^ (1 << position), topology)
                distances.append((baseline ^ changed).bit_count())
    return distances


def main():
    rng = random.Random(20261231)
    zero_topology = 0
    repeated_topology = make_repeated_source_topology()
    for _ in range(64):
        neurons = rng.getrandbits(NEURONS)
        assert _apply_neuron_layer(neurons, zero_topology) == neurons
        assert _apply_neuron_layer(neurons, repeated_topology) == neurons

    stats = [source_statistics(rng.getrandbits(TOPOLOGY_BITS)) for _ in range(256)]
    duplicate_mean = sum(x[0] for x in stats) / len(stats)
    self_mean = sum(x[1] for x in stats) / len(stats)
    distinct_mean = sum(x[2] for x in stats) / len(stats)
    distances = differential_sample()

    print("DEGENERATE_TOPOLOGY_IDENTITY_CASES=2 verified_on_64_states_each")
    print("RANDOM_TOPOLOGY_SAMPLES={}".format(len(stats)))
    print("MEAN_TARGETS_WITH_DUPLICATE_SOURCES={:.3f}/128".format(duplicate_mean))
    print("MEAN_SELF_REFERENCES={:.3f}/512".format(self_mean))
    print("MEAN_DISTINCT_SOURCES_PER_TARGET={:.4f}/4".format(distinct_mean))
    print("NEURON_LAYER_DIFFERENTIAL_SAMPLES={}".format(len(distances)))
    print("NEURON_LAYER_DIFFERENTIAL_MEAN={:.3f}/128".format(
        sum(distances) / len(distances)))
    print("NEURON_LAYER_DIFFERENTIAL_RANGE={}..{}".format(
        min(distances), max(distances)))


if __name__ == "__main__":
    main()
