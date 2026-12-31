"""Independent, deliberately straightforward v3.1 reference model.

This module does not import the production implementation. Neurons are held
as a list of bits and updated one gate at a time, making it useful for
differential testing. The Feistel arithmetic follows the written specification.
"""
N = 128
DEGREE = 4
EDGE_COUNT = N * DEGREE
ADDR_BITS = 7
TOPOLOGY_BITS = EDGE_COUNT * ADDR_BITS
HALF_BITS = TOPOLOGY_BITS // 2
HALF_MASK = (1 << HALF_BITS) - 1
TOPOLOGY_MASK = (1 << TOPOLOGY_BITS) - 1
STATE_BITS = N + TOPOLOGY_BITS
STATE_MASK = (1 << STATE_BITS) - 1
ROUNDS = 24
REWIRE_ROUNDS = 12
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def rotl(x, amount):
    amount %= HALF_BITS
    x &= HALF_MASK
    return ((x << amount) | (x >> (HALF_BITS - amount))) & HALF_MASK


def round_constant(i):
    mask = (1 << 64) - 1
    x = (0x9E3779B97F4A7C15 * (i + 1)) & mask
    y = (0xD1B54A32D192ED03 * (i + 3)) & mask
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & mask
    x ^= x >> 27
    y ^= y >> 31
    y = (y * 0x94D049BB133111EB) & mask
    y ^= y >> 29
    return x | (y << 64)


def tweak(neurons):
    out = 0
    for block in range(TOPOLOGY_BITS // N):
        out |= neurons << (block * N)
    return out & HALF_MASK


def feistel_f(right, neurons, r):
    a = rotl(right, 17 + 11 * r)
    b = rotl(right, 43 + 7 * r)
    c = rotl(right, 91 + 13 * r)
    d = rotl(right, 137 + 17 * r)
    nonlinear = (b & c) ^ (a & d) ^ (c & d)
    keyed = rotl(tweak(neurons), 19 + 23 * r)
    constant = round_constant(r) | (round_constant(r + 29) << 128)
    return (a ^ d ^ nonlinear ^ keyed ^ constant) & HALF_MASK


def rewire(topology, neurons):
    left = topology & HALF_MASK
    right = (topology >> HALF_BITS) & HALF_MASK
    for r in range(REWIRE_ROUNDS):
        left, right = right, (left ^ feistel_f(right, neurons, r)) & HALF_MASK
    return left | (right << HALF_BITS)


def neuron_layer(neurons, topology):
    bits = [(neurons >> i) & 1 for i in range(N)]
    for target in range(N):
        addresses = [
            (topology >> ((target * DEGREE + slot) * ADDR_BITS)) & 0x7F
            for slot in range(DEGREE)
        ]
        for i, j in PAIRS:
            a, b = addresses[i], addresses[j]
            if a != target and b != target:
                bits[target] ^= bits[a] & bits[b]
    return sum(bit << i for i, bit in enumerate(bits))


def permute(state):
    if not isinstance(state, int) or isinstance(state, bool) or not 0 <= state <= STATE_MASK:
        raise ValueError("state out of range")
    neurons = state & ((1 << N) - 1)
    topology = (state >> N) & TOPOLOGY_MASK
    for r in range(ROUNDS):
        rc = round_constant(r) & ((1 << N) - 1)
        neurons ^= rc
        neurons = neuron_layer(neurons, topology)
        topology = rewire(topology, neurons)
    return neurons | (topology << N)
