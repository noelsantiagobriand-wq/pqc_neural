"""Local GF(2) observability screen for hidden sponge capacity state.

A random full state is treated as the post-absorption state. The public
transcript consists of consecutive 256-bit rate slices, with the permutation
applied between slices. We flip sampled capacity bits in the initial state
and measure the exact Boolean first derivative of the transcript.

This is a local Jacobian-rank diagnostic, NOT a practical state-recovery
attack: it assumes the base state for constructing derivatives is known.
"""
from __future__ import annotations

import random

from pqc_neural.sponge_v3 import (
    STATE_BITS, RATE_BYTES, _permute_int,
)

RATE_BITS = RATE_BYTES * 8
RATE_MASK = (1 << RATE_BITS) - 1
CAPACITY_START = RATE_BITS
CAPACITY_BITS = STATE_BITS - RATE_BITS
DIRECTIONS = 512
BLOCKS = 16
SEED = 0x0B5E7AB1117


def rate_transcript(state: int, blocks: int) -> list[int]:
    """Return successive exposed rate blocks from a chosen full state."""
    out = []
    for index in range(blocks):
        out.append(state & RATE_MASK)
        if index + 1 < blocks:
            state = _permute_int(state)
    return out


def gf2_rank(columns: list[int]) -> int:
    """Rank of bit-packed column vectors over GF(2)."""
    pivots: dict[int, int] = {}
    rank = 0
    for value in columns:
        while value:
            pivot = value.bit_length() - 1
            previous = pivots.get(pivot)
            if previous is None:
                pivots[pivot] = value
                rank += 1
                break
            value ^= previous
    return rank


def main() -> None:
    rng = random.Random(SEED)
    base = rng.getrandbits(STATE_BITS)
    positions = rng.sample(
        range(CAPACITY_START, STATE_BITS), DIRECTIONS
    )

    base_blocks = rate_transcript(base, BLOCKS)
    derivatives: list[list[int]] = [[] for _ in range(DIRECTIONS)]
    for column, position in enumerate(positions):
        changed = rate_transcript(base ^ (1 << position), BLOCKS)
        for block in range(BLOCKS):
            derivatives[column].append(changed[block] ^ base_blocks[block])

    print("CAPACITY_TO_RATE_LOCAL_JACOBIAN_ATTACK")
    print(f"STATE_BITS={STATE_BITS} RATE_BITS={RATE_BITS} "
          f"CAPACITY_BITS={CAPACITY_BITS}")
    print(f"DIRECTIONS={DIRECTIONS} BLOCKS={BLOCKS} "
          f"TRANSCRIPT_BITS={BLOCKS * RATE_BITS} SEED={SEED}")

    for count in (1, 2, 4, 8, 16):
        columns = []
        for blocks in derivatives:
            packed = 0
            for index in range(count):
                packed |= blocks[index] << (index * RATE_BITS)
            columns.append(packed)
        rank = gf2_rank(columns)
        weights = [value.bit_count() for value in columns]
        mean_weight = sum(weights) / len(weights)
        print(f"PREFIX_BLOCKS={count} OUTPUT_BITS={count * RATE_BITS} "
              f"JACOBIAN_RANK={rank}/{DIRECTIONS} "
              f"MEAN_COLUMN_WEIGHT={mean_weight:.2f}/"
              f"{count * RATE_BITS}")

    final_rank = gf2_rank([
        sum(block << (index * RATE_BITS)
            for index, block in enumerate(blocks))
        for blocks in derivatives
    ])
    print("RESULT=" + (
        "FULL_RANK_ON_SAMPLED_CAPACITY_DIRECTIONS"
        if final_rank == DIRECTIONS
        else "LOCAL_JACOBIAN_RANK_DEFICIENCY_FOUND"
    ))
    print("SCOPE=LOCAL_DERIVATIVE_RANK_ONLY_NOT_PRACTICAL_STATE_RECOVERY")


if __name__ == "__main__":
    main()
