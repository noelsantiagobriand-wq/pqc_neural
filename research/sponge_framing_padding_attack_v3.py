"""Chosen-input framing, padding-boundary, and XOF-prefix attack.

Checks the injectivity of the byte framing and padded absorption encoding over
an adversarial boundary corpus, then checks output-prefix consistency around
rate boundaries and finite-corpus domain separation. This is an interface
invariant audit, not a cryptographic security proof.
"""
from __future__ import annotations

import itertools
from pqc_neural.sponge_v3 import (
    RATE_BYTES, _frame, neural_sponge_xof,
)

RATE = RATE_BYTES
DOMAINS = (b"a", b"b", b"xof", b"hash", b"\x00", b"\xff", b"ab", b"ba")


def pad(frame: bytes) -> bytes:
    padded = frame + b"\x01"
    padded += b"\x00" * ((RATE - len(padded) % RATE) % RATE)
    return padded[:-1] + bytes([padded[-1] | 0x80])


def corpus() -> list[tuple[bytes, bytes]]:
    messages = {b""}
    for n in list(range(0, 2 * RATE + 2)) + [3 * RATE - 1, 3 * RATE, 3 * RATE + 1, 255, 256]:
        messages.add(bytes(n))
        messages.add(bytes([0xff]) * n)
        messages.add(bytes((i * 73 + n) & 255 for i in range(n)))
    return [(m, d) for m, d in itertools.product(sorted(messages), DOMAINS)]


def framing_attack() -> None:
    seen_frames: dict[bytes, tuple[bytes, bytes]] = {}
    seen_padded: dict[bytes, tuple[bytes, bytes]] = {}
    cases = corpus()
    for message, domain in cases:
        framed = _frame(message, domain)
        padded = pad(framed)
        prior = seen_frames.get(framed)
        assert prior is None or prior == (message, domain), (
            "FRAME COLLISION", prior, (message, domain)
        )
        prior = seen_padded.get(padded)
        assert prior is None or prior == (message, domain), (
            "PADDED ABSORPTION COLLISION", prior, (message, domain)
        )
        seen_frames[framed] = (message, domain)
        seen_padded[padded] = (message, domain)
    print(f"FRAMING_CASES={len(cases)} UNIQUE_FRAMES={len(seen_frames)}")
    print(f"UNIQUE_PADDED_ENCODINGS={len(seen_padded)}")
    print("FRAME_AND_PADDING_COLLISIONS=0")


def prefix_and_domain_attack() -> None:
    messages = [
        b"", b"\x00", b"\xff" * 31, b"\x00" * 32,
        bytes(range(32)), bytes(range(33)),
        b"A" * 63, b"B" * 64, b"C" * 65,
    ]
    lengths = (0, 1, RATE - 1, RATE, RATE + 1, 2 * RATE - 1,
               2 * RATE, 2 * RATE + 1)
    prefix_checks = 0
    for message in messages:
        maximum = max(lengths)
        full = neural_sponge_xof(message, maximum, domain=b"prefix-attack")
        for n in lengths:
            short = neural_sponge_xof(message, n, domain=b"prefix-attack")
            assert short == full[:n], ("XOF PREFIX FAILURE", len(message), n)
            prefix_checks += 1
    print(f"XOF_PREFIX_CHECKS={prefix_checks} PREFIX_FAILURES=0")

    outputs: dict[bytes, tuple[bytes, bytes]] = {}
    for message in messages:
        for domain in DOMAINS:
            out = neural_sponge_xof(message, 32, domain=domain)
            previous = outputs.get(out)
            assert previous is None or previous == (message, domain), (
                "FINITE-CORPUS DOMAIN/MESSAGE OUTPUT COLLISION",
                previous, (message, domain)
            )
            outputs[out] = (message, domain)
    print(f"DOMAIN_SEPARATION_CASES={len(messages) * len(DOMAINS)}")
    print("FINITE_CORPUS_32_BYTE_OUTPUT_COLLISIONS=0")


def main() -> None:
    print("SPONGE_FRAMING_PADDING_BOUNDARY_ATTACK")
    print(f"RATE_BYTES={RATE}")
    framing_attack()
    prefix_and_domain_attack()
    print("RESULT=NO_FRAMING_PADDING_OR_PREFIX_FAILURE_FOUND")


if __name__ == "__main__":
    main()
