"""Full-permutation confirmation of exposed-slice topology differentials.

For chosen one-bit differences in the 3712-bit input state, evaluate the
complete 24-round permutation and inspect only its 256-bit public rate:
128 neuron bits plus the first 128 topology bits. Compare differential
weights and maximum coordinate biases/correlations with random 256-bit
differential vectors. This is a statistical distinguisher screen, not proof.
"""
from __future__ import annotations

import random
import numpy as np

from pqc_neural.sponge_v3 import _permute_int, STATE_BITS, NEURONS, RATE_BYTES

SAMPLES = 512
NULL_REPLICATES = 128
RATE_BITS = RATE_BYTES * 8
RATE_MASK = (1 << RATE_BITS) - 1
SEED = 0xF011_2027
FAMILIES = (
    ("topology_bit_0", NEURONS + 0),
    ("topology_bit_116", NEURONS + 116),
    ("topology_bit_1734", NEURONS + 1734),
    ("topology_bit_1792", NEURONS + 1792),
    ("topology_bit_1849", NEURONS + 1849),
    ("topology_bit_3583", NEURONS + 3583),
    ("neuron_bit_0_control", 0),
    ("neuron_bit_63_control", 63),
    ("neuron_bit_127_control", 127),
)


def bit_matrix(values: list[int]) -> np.ndarray:
    return np.asarray(
        [[(value >> bit) & 1 for bit in range(RATE_BITS)] for value in values],
        dtype=np.uint8,
    )


def metrics(data: np.ndarray) -> tuple[float, int, float, tuple[int, int]]:
    rates = data.mean(axis=0)
    bias_idx = int(np.argmax(np.abs(rates - 0.5)))
    max_bias = float(abs(rates[bias_idx] - 0.5))
    centered = data.astype(np.float64)
    centered -= centered.mean(axis=0)
    norms = np.sqrt((centered * centered).sum(axis=0))
    denom = norms[:, None] * norms[None, :]
    corr = np.zeros((RATE_BITS, RATE_BITS), dtype=np.float64)
    valid = denom > 0
    corr[valid] = np.abs((centered.T @ centered)[valid] / denom[valid])
    np.fill_diagonal(corr, 0.0)
    i, j = np.unravel_index(int(corr.argmax()), corr.shape)
    return max_bias, bias_idx, float(corr[i, j]), (int(i), int(j))


def null_distribution(rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    biases = np.empty(NULL_REPLICATES, dtype=np.float64)
    corrs = np.empty(NULL_REPLICATES, dtype=np.float64)
    for rep in range(NULL_REPLICATES):
        raw = np.fromiter(
            (rng.getrandbits(1) for _ in range(SAMPLES * RATE_BITS)),
            dtype=np.uint8, count=SAMPLES * RATE_BITS,
        ).reshape(SAMPLES, RATE_BITS)
        biases[rep], _, corrs[rep], _ = metrics(raw)
    return biases, corrs


def main():
    rng = random.Random(SEED)
    null_bias, null_corr = null_distribution(random.Random(SEED ^ 0xBAD5EED))
    bias_q95 = float(np.quantile(null_bias, 0.95, method="lower"))
    corr_q95 = float(np.quantile(null_corr, 0.95, method="lower"))
    print("FULL_PERMUTATION_EXPOSED_RATE_TOPOLOGY_DIFFERENTIAL_ATTACK")
    print(f"STATE_BITS={STATE_BITS} ROUNDS=24 RATE_BITS={RATE_BITS} SAMPLES={SAMPLES}")
    print(f"NULL_REPLICATES={NULL_REPLICATES} NULL_MAX_BIAS_Q95={bias_q95:.5f} NULL_MAX_CORR_Q95={corr_q95:.5f}")

    for name, input_bit in FAMILIES:
        diffs = []
        for _ in range(SAMPLES):
            state = rng.getrandbits(STATE_BITS)
            first = _permute_int(state) & RATE_MASK
            second = _permute_int(state ^ (1 << input_bit)) & RATE_MASK
            diffs.append(first ^ second)
        data = bit_matrix(diffs)
        weights = data.sum(axis=1)
        bias, bit, corr, pair = metrics(data)
        print(
            f"FAMILY={name} input_bit={input_bit} "
            f"mean_rate_diff={weights.mean():.4f}/{RATE_BITS} "
            f"sd={weights.std(ddof=1):.4f} min={weights.min()} max={weights.max()} "
            f"max_bit_bias={bias:.5f} bit={bit} max_pair_corr={corr:.5f} pair={pair} "
            f"bias_q95={bias_q95:.5f} corr_q95={corr_q95:.5f} "
            f"flags={','.join(x for x, ok in (('BIAS', bias > bias_q95), ('CORR', corr > corr_q95)) if ok) or 'NONE'}"
        )
    print("SCOPE=COMPLETE_24_ROUND_PERMUTATION_RATE_ONLY; NOT_A_HASH_COLLISION_OR_STATE_RECOVERY_ATTACK")


if __name__ == "__main__":
    main()
