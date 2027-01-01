"""Independent confirmation and positional map of exposed-slice rewiring bias.

The prior screen found very low Hamming weights for differences at topology
bits 0, midpoint and last. This follow-up uses a fresh seed and larger samples,
then maps 32 evenly spaced topology input bits. It records full output-slice
coordinate rates for the three strongest candidates.
"""
from __future__ import annotations

import random
import numpy as np

from pqc_neural.sponge_v3 import _rewire, NEURONS, TOPOLOGY_BITS

CONFIRM_SAMPLES = 4096
MAP_SAMPLES = 256
MAP_POSITIONS = 32
WIDTH = 128
MASK = (1 << WIDTH) - 1
SEED = 0xC0F1_2027
CANDIDATES = (0, TOPOLOGY_BITS // 2, TOPOLOGY_BITS - 1)


def output_diff(rng: random.Random, position: int) -> int:
    topology = rng.getrandbits(TOPOLOGY_BITS)
    neurons = rng.getrandbits(NEURONS)
    first = _rewire(topology, neurons) & MASK
    second = _rewire(topology ^ (1 << position), neurons) & MASK
    return first ^ second


def collect(rng: random.Random, position: int, count: int) -> np.ndarray:
    rows = np.empty((count, WIDTH), dtype=np.uint8)
    weights = np.empty(count, dtype=np.uint16)
    for i in range(count):
        delta = output_diff(rng, position)
        weights[i] = delta.bit_count()
        rows[i] = [(delta >> bit) & 1 for bit in range(WIDTH)]
    return rows, weights


def main():
    rng = random.Random(SEED)
    print("EXPOSED_TOPOLOGY_SLICE_DIFFERENTIAL_CONFIRMATION")
    print(f"SEED={SEED} CONFIRM_SAMPLES={CONFIRM_SAMPLES} MAP_SAMPLES={MAP_SAMPLES}")
    print(f"TOPOLOGY_BITS={TOPOLOGY_BITS} EXPOSED_BITS={WIDTH}")
    for position in CANDIDATES:
        rows, weights = collect(rng, position, CONFIRM_SAMPLES)
        rates = rows.mean(axis=0)
        order = np.argsort(np.abs(rates - 0.5))[::-1][:8]
        print(
            f"CONFIRM position={position} mean_weight={weights.mean():.4f}/128 "
            f"sd={weights.std(ddof=1):.4f} min={weights.min()} max={weights.max()} "
            f"max_bias={np.max(np.abs(rates - 0.5)):.5f} "
            f"biased_coordinates=" + ",".join(
                f"{int(bit)}:{rates[bit]:.4f}" for bit in order
            )
        )

    positions = sorted({round(i * (TOPOLOGY_BITS - 1) / (MAP_POSITIONS - 1))
                        for i in range(MAP_POSITIONS)})
    print(f"POSITION_MAP_COUNT={len(positions)}")
    means = []
    for position in positions:
        _, weights = collect(rng, position, MAP_SAMPLES)
        means.append(float(weights.mean()))
        print(f"MAP position={position} mean_weight={weights.mean():.3f}/128 sd={weights.std(ddof=1):.3f}")
    print(
        f"MAP_SUMMARY min_mean={min(means):.3f} at={positions[int(np.argmin(means))]} "
        f"max_mean={max(means):.3f} at={positions[int(np.argmax(means))]} "
        f"median_mean={float(np.median(means)):.3f}"
    )
    print("SCOPE=ISOLATED_REWIRING_COMPONENT; FULL_SPONGE_ORACLE_NOT_TESTED")


if __name__ == "__main__":
    main()
