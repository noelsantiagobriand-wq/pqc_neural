"""Chosen-tweak differential attack on the topology bits exposed by the sponge rate.

The sponge rate reveals all 128 neuron bits and the lowest 128 topology bits.
This experiment isolates the 12-round rewiring map and asks whether chosen
single-bit differences in its neuron tweak or topology input leave detectable
bias/correlation in that *observable 128-bit topology slice*.

It compares six preselected difference families with a random 128-bit
differential null. This is a statistical screen, not state recovery.
"""
from __future__ import annotations

import random
import numpy as np

from pqc_neural.sponge_v3 import _rewire, NEURONS, _HALF_BITS, TOPOLOGY_BITS

SAMPLES = 1024
NULL_REPLICATES = 128
EXPOSED_TOPOLOGY_BITS = 128
SEED = 0x7A1E_2027
FAMILIES = (
    ("tweak_neuron_0", "tweak", 0),
    ("tweak_neuron_63", "tweak", 63),
    ("tweak_neuron_127", "tweak", 127),
    ("topology_bit_0", "topology", 0),
    ("topology_bit_middle", "topology", TOPOLOGY_BITS // 2),
    ("topology_bit_last", "topology", TOPOLOGY_BITS - 1),
)


def bits128(values: list[int]) -> np.ndarray:
    return np.asarray(
        [[(value >> bit) & 1 for bit in range(EXPOSED_TOPOLOGY_BITS)]
         for value in values],
        dtype=np.uint8,
    )


def metrics(data: np.ndarray) -> tuple[float, int, float, tuple[int, int]]:
    means = data.mean(axis=0)
    bias_idx = int(np.argmax(np.abs(means - 0.5)))
    max_bias = float(abs(means[bias_idx] - 0.5))

    centered = data.astype(np.float64)
    centered -= centered.mean(axis=0)
    norms = np.sqrt((centered * centered).sum(axis=0))
    denom = norms[:, None] * norms[None, :]
    corr = np.zeros((EXPOSED_TOPOLOGY_BITS, EXPOSED_TOPOLOGY_BITS), dtype=np.float64)
    valid = denom > 0
    corr[valid] = np.abs((centered.T @ centered)[valid] / denom[valid])
    np.fill_diagonal(corr, 0.0)
    i, j = np.unravel_index(int(corr.argmax()), corr.shape)
    return max_bias, bias_idx, float(corr[i, j]), (int(i), int(j))


def random_null(rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    max_biases = np.empty(NULL_REPLICATES, dtype=np.float64)
    max_corrs = np.empty(NULL_REPLICATES, dtype=np.float64)
    for rep in range(NULL_REPLICATES):
        sample = np.fromiter(
            (rng.getrandbits(1)
             for _ in range(SAMPLES * EXPOSED_TOPOLOGY_BITS)),
            dtype=np.uint8,
            count=SAMPLES * EXPOSED_TOPOLOGY_BITS,
        ).reshape(SAMPLES, EXPOSED_TOPOLOGY_BITS)
        bias, _, corr, _ = metrics(sample)
        max_biases[rep] = bias
        max_corrs[rep] = corr
    return max_biases, max_corrs


def main():
    rng = random.Random(SEED)
    null_bias, null_corr = random_null(random.Random(SEED ^ 0xBADC0DE))
    bias_q95 = float(np.quantile(null_bias, 0.95, method="lower"))
    corr_q95 = float(np.quantile(null_corr, 0.95, method="lower"))
    print("EXPOSED_TOPOLOGY_SLICE_REWIRING_DIFFERENTIAL_ATTACK")
    print(f"SAMPLES={SAMPLES} NULL_REPLICATES={NULL_REPLICATES} EXPOSED_BITS={EXPOSED_TOPOLOGY_BITS}")
    print(f"TOPOLOGY_BITS={TOPOLOGY_BITS} HALF_BITS={_HALF_BITS}")
    print(f"RANDOM_NULL_MAX_BIAS_Q95={bias_q95:.5f} MAX={float(null_bias.max()):.5f}")
    print(f"RANDOM_NULL_MAX_PAIR_CORR_Q95={corr_q95:.5f} MAX={float(null_corr.max()):.5f}")

    exceeded = []
    for name, kind, position in FAMILIES:
        rows = []
        for _ in range(SAMPLES):
            topology = rng.getrandbits(TOPOLOGY_BITS)
            neurons = rng.getrandbits(NEURONS)
            if kind == "tweak":
                other_topology = topology
                other_neurons = neurons ^ (1 << position)
            else:
                other_topology = topology ^ (1 << position)
                other_neurons = neurons
            first = _rewire(topology, neurons) & ((1 << EXPOSED_TOPOLOGY_BITS) - 1)
            second = _rewire(other_topology, other_neurons) & ((1 << EXPOSED_TOPOLOGY_BITS) - 1)
            rows.append(first ^ second)

        data = bits128(rows)
        weights = data.sum(axis=1)
        mean_weight = float(weights.mean())
        weight_z = (mean_weight - EXPOSED_TOPOLOGY_BITS / 2) / (
            (EXPOSED_TOPOLOGY_BITS / 4 / SAMPLES) ** 0.5
        )
        bias, bit, corr, pair = metrics(data)
        flags = []
        if bias > bias_q95:
            flags.append("BIAS")
        if corr > corr_q95:
            flags.append("CORR")
        if flags:
            exceeded.append(name)
        print(
            f"FAMILY={name} mean_diff_weight={mean_weight:.4f}/128 "
            f"mean_z={weight_z:+.3f} max_bit_bias={bias:.5f} bit={bit} "
            f"max_pair_corr={corr:.5f} pair={pair} "
            f"bias_q95={bias_q95:.5f} corr_q95={corr_q95:.5f} "
            f"flags={','.join(flags) if flags else 'NONE'}"
        )

    print("RESULT=" + (
        "CANDIDATE_EXPOSED_SLICE_DIFFERENTIAL_SIGNAL:" + ",".join(exceeded)
        if exceeded else "NO_EXPOSED_SLICE_DIFFERENTIAL_SIGNAL_ABOVE_NULL"
    ))
    print("SCOPE=ISOLATED_REWIRING_COMPONENT; NOT_A_FULL_SPONGE_ATTACK")


if __name__ == "__main__":
    main()
