"""Independent confirmation of two post-hoc differential bit-bias candidates.

The previous screen identified output bits 970 and 1943 as maxima for two
chosen input differences. This follow-up uses fresh base states, larger
batches, and a repeated random-permutation null calibrated at the same batch
size. Candidate bits are reported separately from the global maximum to make
the post-selection issue explicit.
"""
from __future__ import annotations

import random

import numpy as np

from pqc_neural.sponge_v3 import STATE_BITS, _MASK_STATE, _permute_int

SAMPLES_PER_BATCH = 2048
BATCHES = 2
NULL_REPLICATES = 128
CANDIDATES = {
    "neuron_bit_127": (1 << 127, 970),
    "topology_bit_middle": (1 << (128 + (STATE_BITS - 128) // 2), 1943),
}


def bits_from_ints(values: list[int]) -> np.ndarray:
    packed = np.empty((len(values), (STATE_BITS + 7) // 8), dtype=np.uint8)
    for i, value in enumerate(values):
        packed[i] = np.frombuffer(
            value.to_bytes((STATE_BITS + 7) // 8, "little"), dtype=np.uint8
        )
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :STATE_BITS].astype(np.uint8)


def null_matrix(rng: random.Random) -> np.ndarray:
    values = []
    for _ in range(SAMPLES_PER_BATCH):
        value = rng.getrandbits(STATE_BITS)
        while value == 0:
            value = rng.getrandbits(STATE_BITS)
        values.append(value)
    return bits_from_ints(values)


def actual_matrix(delta: int, rng: random.Random) -> np.ndarray:
    differences = []
    for _ in range(SAMPLES_PER_BATCH):
        x = rng.getrandbits(STATE_BITS) & _MASK_STATE
        differences.append(_permute_int(x) ^ _permute_int(x ^ delta))
    return bits_from_ints(differences)


def summarize(matrix: np.ndarray, candidate_bit: int):
    counts = matrix.sum(axis=0, dtype=np.int64)
    biases = np.abs(counts / len(matrix) - 0.5)
    return (
        int(counts[candidate_bit]),
        float(counts[candidate_bit] / len(matrix)),
        float(biases.max()),
        int(biases.argmax()),
    )


def main():
    rng = random.Random(0xC0FFEE9701943)
    print("FULL_PERMUTATION_DIFFERENTIAL_BIAS_CONFIRMATION")
    print(
        f"STATE_BITS={STATE_BITS} SAMPLES_PER_BATCH={SAMPLES_PER_BATCH} "
        f"BATCHES={BATCHES} NULL_REPLICATES={NULL_REPLICATES}"
    )

    null_maxima = []
    for _ in range(NULL_REPLICATES):
        null_maxima.append(summarize(null_matrix(rng), 0)[2])
    null_q95 = float(np.quantile(null_maxima, 0.95))
    print(
        f"NULL global_max_bias median={np.median(null_maxima):.5f} "
        f"q95={null_q95:.5f} max={max(null_maxima):.5f}"
    )

    for name, (delta, candidate_bit) in CANDIDATES.items():
        print(f"CANDIDATE={name} output_bit={candidate_bit}")
        for batch in range(BATCHES):
            matrix = actual_matrix(delta, rng)
            count, rate, max_bias, max_bit = summarize(matrix, candidate_bit)
            print(
                f"  BATCH={batch+1} candidate_ones={count}/{SAMPLES_PER_BATCH} "
                f"candidate_rate={rate:.5f} candidate_bias={abs(rate-0.5):.5f} "
                f"global_max_bias={max_bias:.5f} global_max_bit={max_bit} "
                f"null_global_q95={null_q95:.5f}"
            )


if __name__ == "__main__":
    main()
