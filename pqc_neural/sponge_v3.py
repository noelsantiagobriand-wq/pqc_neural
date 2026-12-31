"""Experimental self-rewiring neural sponge v3.

The 640-bit permutation contains 128 binary neurons and 512 mutable
connection bits. The connection topology is part of the state and is
rewired deterministically from the current neuron values. Neuron updates
are topology-controlled Toffoli gates. The complete transition is built
from reversible operations and has an explicit inverse.

SECURITY WARNING: this is an unreviewed research construction. Bijectivity,
round-trip tests, avalanche measurements, and statistical tests do NOT
establish cryptographic security or post-quantum security. Do not use it
for keys, signatures, encryption, authentication, or real secrets.
"""
from __future__ import annotations

from itertools import combinations

NEURONS = 128
DEGREE = 4
EDGE_COUNT = NEURONS * DEGREE
STATE_BITS = NEURONS + EDGE_COUNT
STATE_BYTES = STATE_BITS // 8
RATE_BYTES = 32
CAPACITY_BITS = STATE_BITS - RATE_BYTES * 8
ROUNDS = 24
_OFFSETS = (1, 7, 29, 53)
_PAIRS = tuple(combinations(range(DEGREE), 2))
_MASK = (1 << STATE_BITS) - 1


def _edge_index(target: int, slot: int) -> int:
    return target * DEGREE + slot


def _source(target: int, slot: int) -> int:
    return (target + _OFFSETS[slot]) % NEURONS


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


def _apply_neuron_layer(neurons: int, topology: int, reverse: bool = False) -> int:
    targets = range(NEURONS - 1, -1, -1) if reverse else range(NEURONS)
    pairs = tuple(reversed(_PAIRS)) if reverse else _PAIRS
    for target in targets:
        for left, right in pairs:
            if ((topology >> _edge_index(target, left)) & 1) and ((topology >> _edge_index(target, right)) & 1):
                a, b = _source(target, left), _source(target, right)
                neurons ^= (((neurons >> a) & 1) & ((neurons >> b) & 1)) << target
    return neurons


def _rewire(neurons: int, topology: int) -> int:
    toggles = 0
    for target in range(NEURONS):
        if (neurons >> target) & 1:
            for slot in range(DEGREE):
                if (neurons >> _source(target, slot)) & 1:
                    toggles |= 1 << _edge_index(target, slot)
    return topology ^ toggles


def _permute_int(state: int) -> int:
    if not isinstance(state, int) or isinstance(state, bool) or not 0 <= state <= _MASK:
        raise ValueError(f"state must be an integer in [0, 2^{STATE_BITS})")
    neuron_mask = (1 << NEURONS) - 1
    neurons, topology = state & neuron_mask, state >> NEURONS
    for r in range(ROUNDS):
        neurons ^= _round_constant(r)
        neurons = _apply_neuron_layer(neurons, topology)
        topology = _rewire(neurons, topology)
    return neurons | (topology << NEURONS)


def _invert_int(state: int) -> int:
    if not isinstance(state, int) or isinstance(state, bool) or not 0 <= state <= _MASK:
        raise ValueError(f"state must be an integer in [0, 2^{STATE_BITS})")
    neuron_mask = (1 << NEURONS) - 1
    neurons, topology = state & neuron_mask, state >> NEURONS
    for r in range(ROUNDS - 1, -1, -1):
        topology = _rewire(neurons, topology)
        neurons = _apply_neuron_layer(neurons, topology, reverse=True)
        neurons ^= _round_constant(r)
    return neurons | (topology << NEURONS)


def neural_permute(state: bytes) -> bytes:
    """Apply the experimental 640-bit self-rewiring permutation."""
    if not isinstance(state, bytes):
        raise TypeError("state must be bytes")
    if len(state) != STATE_BYTES:
        raise ValueError(f"state must be exactly {STATE_BYTES} bytes")
    return _permute_int(int.from_bytes(state, "little")).to_bytes(STATE_BYTES, "little")


def neural_permute_inverse(state: bytes) -> bytes:
    """Invert neural_permute; included to test reversibility."""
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
    return (b"PQCN-SELF-REWIRING-SPONGE-V3\x00" + bytes([len(domain)])
            + domain + len(data).to_bytes(8, "big") + data)


def neural_sponge_xof(data: bytes, out_bytes: int, domain: bytes = b"xof") -> bytes:
    """Experimental sponge XOF. Do not use for real secrets or protocols."""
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
