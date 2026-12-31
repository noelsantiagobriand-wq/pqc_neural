"""Experimental self-rewiring neural sponge v3.1.

The topology stores four 7-bit source-neuron addresses per neuron. A
state-tweaked Feistel permutation rewrites all 512 addresses each round.
Neuron updates use the current topology as controls. The complete transition
has an explicit inverse.

RESEARCH ONLY. No cryptographic or post-quantum security claim is made.
"""
from __future__ import annotations

NEURONS = 128
DEGREE = 4
EDGE_COUNT = NEURONS * DEGREE
ADDRESS_BITS = 7
TOPOLOGY_BITS = EDGE_COUNT * ADDRESS_BITS
STATE_BITS = NEURONS + TOPOLOGY_BITS
STATE_BYTES = STATE_BITS // 8
RATE_BYTES = 32
CAPACITY_BITS = STATE_BITS - RATE_BYTES * 8
ROUNDS = 24
REWIRE_ROUNDS = 12
_MASK_NEURONS = (1 << NEURONS) - 1
_MASK_ADDRESS = (1 << ADDRESS_BITS) - 1
_MASK_HALF = (1 << (TOPOLOGY_BITS // 2)) - 1
_MASK_TOPOLOGY = (1 << TOPOLOGY_BITS) - 1
_MASK_STATE = (1 << STATE_BITS) - 1
_HALF_BITS = TOPOLOGY_BITS // 2
_OFFSETS = (1, 7, 29, 53)


def _rotl(value: int, shift: int, width: int = _HALF_BITS) -> int:
    mask = (1 << width) - 1
    shift %= width
    value &= mask
    return ((value << shift) | (value >> (width - shift))) & mask


def _round_constant(round_index: int) -> int:
    x = (0x9E3779B97F4A7C15 * (round_index + 1)) & ((1 << 64) - 1)
    y = (0xD1B54A32D192ED03 * (round_index + 3)) & ((1 << 64) - 1)
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    x ^= x >> 27
    y ^= y >> 31
    y = (y * 0x94D049BB133111EB) & ((1 << 64) - 1)
    y ^= y >> 29
    return x | (y << 64)


def _neuron_tweak(neurons: int) -> int:
    tweak = 0
    for i in range(TOPOLOGY_BITS // NEURONS):
        tweak |= neurons << (i * NEURONS)
    return tweak & _MASK_HALF


def _feistel_f(right: int, neurons: int, round_index: int) -> int:
    tweak = _neuron_tweak(neurons)
    a = _rotl(right, 17 + 11 * round_index)
    b = _rotl(right, 43 + 7 * round_index)
    c = _rotl(right, 91 + 13 * round_index)
    d = _rotl(right, 137 + 17 * round_index)
    nonlinear = (b & c) ^ (a & d) ^ (c & d)
    keyed = _rotl(tweak, 19 + 23 * round_index)
    constant = (_round_constant(round_index) |
                (_round_constant(round_index + 29) << 128))
    return (a ^ d ^ nonlinear ^ keyed ^ constant) & _MASK_HALF


def _rewire(topology: int, neurons: int) -> int:
    left = topology & _MASK_HALF
    right = (topology >> _HALF_BITS) & _MASK_HALF
    for r in range(REWIRE_ROUNDS):
        left, right = right, (left ^ _feistel_f(right, neurons, r)) & _MASK_HALF
    return left | (right << _HALF_BITS)


def _unrewire(topology: int, neurons: int) -> int:
    left = topology & _MASK_HALF
    right = (topology >> _HALF_BITS) & _MASK_HALF
    for r in range(REWIRE_ROUNDS - 1, -1, -1):
        left, right = (right ^ _feistel_f(left, neurons, r)) & _MASK_HALF, left
    return left | (right << _HALF_BITS)


def _source(topology: int, target: int, slot: int) -> int:
    index = target * DEGREE + slot
    return (topology >> (index * ADDRESS_BITS)) & _MASK_ADDRESS


def _apply_neuron_layer(neurons: int, topology: int, reverse: bool = False) -> int:
    targets = range(NEURONS - 1, -1, -1) if reverse else range(NEURONS)
    slots = range(DEGREE - 1, -1, -1) if reverse else range(DEGREE)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    if reverse:
        pairs = tuple(reversed(pairs))
    for target in targets:
        for left, right in pairs:
            a = _source(topology, target, left)
            b = _source(topology, target, right)
            if a != target and b != target:
                neurons ^= (((neurons >> a) & 1) & ((neurons >> b) & 1)) << target
    return neurons & _MASK_NEURONS


def _permute_int(state: int) -> int:
    if not isinstance(state, int) or isinstance(state, bool) or not 0 <= state <= _MASK_STATE:
        raise ValueError(f"state must be an integer in [0, 2^{STATE_BITS})")
    neurons = state & _MASK_NEURONS
    topology = (state >> NEURONS) & _MASK_TOPOLOGY
    for r in range(ROUNDS):
        neurons ^= _round_constant(r) & _MASK_NEURONS
        neurons = _apply_neuron_layer(neurons, topology)
        topology = _rewire(topology, neurons)
    return neurons | (topology << NEURONS)


def _invert_int(state: int) -> int:
    if not isinstance(state, int) or isinstance(state, bool) or not 0 <= state <= _MASK_STATE:
        raise ValueError(f"state must be an integer in [0, 2^{STATE_BITS})")
    neurons = state & _MASK_NEURONS
    topology = (state >> NEURONS) & _MASK_TOPOLOGY
    for r in range(ROUNDS - 1, -1, -1):
        topology = _unrewire(topology, neurons)
        neurons = _apply_neuron_layer(neurons, topology, reverse=True)
        neurons ^= _round_constant(r) & _MASK_NEURONS
    return neurons | (topology << NEURONS)


def neural_permute(state: bytes) -> bytes:
    """Apply the experimental 3712-bit self-rewiring permutation."""
    if not isinstance(state, bytes):
        raise TypeError("state must be bytes")
    if len(state) != STATE_BYTES:
        raise ValueError(f"state must be exactly {STATE_BYTES} bytes")
    return _permute_int(int.from_bytes(state, "little")).to_bytes(STATE_BYTES, "little")


def neural_permute_inverse(state: bytes) -> bytes:
    """Invert neural_permute; included for correctness testing."""
    if not isinstance(state, bytes):
        raise TypeError("state must be bytes")
    if len(state) != STATE_BYTES:
        raise ValueError(f"state must be exactly {STATE_BYTES} bytes")
    return _invert_int(int.from_bytes(state, "little")).to_bytes(STATE_BYTES, "little")


def _frame(data: bytes, domain: bytes) -> bytes:
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    if not isinstance(domain, bytes) or not domain or len(domain) > 255:
        raise ValueError("domain must be 1..255 bytes")
    return (b"PQCN-SELF-REWIRING-SPONGE-V3.1\x00" + bytes([len(domain)])
            + domain + len(data).to_bytes(8, "big") + data)


def neural_sponge_xof(data: bytes, out_bytes: int, domain: bytes = b"xof") -> bytes:
    """Experimental sponge XOF. Never use for production secrets."""
    if not isinstance(out_bytes, int) or isinstance(out_bytes, bool):
        raise TypeError("out_bytes must be an integer")
    if not 0 <= out_bytes <= (1 << 20):
        raise ValueError("out_bytes must be between 0 and 1 MiB")
    framed = _frame(data, domain)
    state = 0
    padded = framed + b"\x01"
    padded += b"\x00" * ((RATE_BYTES - (len(padded) % RATE_BYTES)) % RATE_BYTES)
    padded = padded[:-1] + bytes([padded[-1] | 0x80])
    for offset in range(0, len(padded), RATE_BYTES):
        state ^= int.from_bytes(padded[offset:offset + RATE_BYTES], "little")
        state = _permute_int(state)
    output = bytearray()
    while len(output) < out_bytes:
        output.extend((state & ((1 << (RATE_BYTES * 8)) - 1)).to_bytes(RATE_BYTES, "little"))
        if len(output) < out_bytes:
            state = _permute_int(state)
    return bytes(output[:out_bytes])


def neural_sponge_hash(data: bytes, out_bytes: int = 32, domain: bytes = b"hash") -> bytes:
    return neural_sponge_xof(data, out_bytes, domain)
