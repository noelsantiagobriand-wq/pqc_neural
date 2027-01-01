"""Neuron-exposure / cross-squeeze state-leakage attack.

The 256-bit rate is laid out as 128 neuron bits followed by 128 topology
bits. Every squeeze block therefore publishes the complete neuron register.
This experiment tests whether that exposed register has exploitable
cross-squeeze linear correlations with itself or the exposed topology slice,
using a matched random-bit null and independent message corpus.

It is a structural leakage screen, not a state-recovery or security proof.
"""
from __future__ import annotations
import random
import numpy as np
from pqc_neural.sponge_v3 import neural_sponge_xof, RATE_BYTES, NEURONS

SAMPLES = 512
BLOCKS = 8
NULL_REPLICATES = 256
WIDTH = RATE_BYTES * 8
SEED = 0x57A7E1EA5EED2027
DOMAIN = b"neuron-exposure-attack"


def exposed(message: bytes) -> np.ndarray:
    out = neural_sponge_xof(message, BLOCKS * RATE_BYTES, domain=DOMAIN)
    bits = np.unpackbits(np.frombuffer(out, dtype=np.uint8), bitorder="little")
    return bits.reshape(BLOCKS, WIDTH)


def max_cross_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, tuple[int, int]]:
    # x,y: samples x coordinates
    a = x.astype(np.float64)
    b = y.astype(np.float64)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    denom = np.sqrt((a * a).sum(axis=0)[:, None] * (b * b).sum(axis=0)[None, :])
    numerator = a.T @ b
    corr = np.zeros_like(numerator)
    valid = denom > 0
    corr[valid] = np.abs(numerator[valid] / denom[valid])
    idx = np.unravel_index(int(corr.argmax()), corr.shape)
    return float(corr[idx]), (int(idx[0]), int(idx[1]))


def metrics(data: np.ndarray) -> dict[str, tuple[float, tuple[int, int]]]:
    # Compare every pair of distinct squeeze blocks and all four semantic
    # coordinate classes: neuron/neuron, neuron/topology, etc.
    classes = {
        "neuron_neuron": (slice(0, NEURONS), slice(0, NEURONS)),
        "neuron_topology": (slice(0, NEURONS), slice(NEURONS, WIDTH)),
        "topology_neuron": (slice(NEURONS, WIDTH), slice(0, NEURONS)),
        "topology_topology": (slice(NEURONS, WIDTH), slice(NEURONS, WIDTH)),
    }
    best = {k: (0.0, (-1, -1, -1, -1)) for k in classes}
    for i in range(BLOCKS):
        for j in range(i + 1, BLOCKS):
            for name, (sx, sy) in classes.items():
                value, (u, v) = max_cross_corr(data[:, i, sx], data[:, j, sy])
                if value > best[name][0]:
                    best[name] = (value, (i, j, u, v))
    return best


def main():
    rng = random.Random(SEED)
    actual = np.empty((SAMPLES, BLOCKS, WIDTH), dtype=np.uint8)
    for i in range(SAMPLES):
        msg = rng.getrandbits(256).to_bytes(32, "little")
        actual[i] = exposed(msg)

    # Basic disclosure diagnostics.
    neurons = actual[:, :, :NEURONS]
    unique_per_block = [len({row.tobytes() for row in neurons[:, b, :]}) for b in range(BLOCKS)]
    mean_transition = [
        float(np.logical_xor(neurons[:, b, :], neurons[:, b + 1, :]).sum(axis=1).mean())
        for b in range(BLOCKS - 1)
    ]
    actual_stats = metrics(actual)

    null_rng = random.Random(SEED ^ 0xA11CE)
    null_max = {name: [] for name in actual_stats}
    for _ in range(NULL_REPLICATES):
        sample = np.fromiter(
            (null_rng.getrandbits(1) for _ in range(SAMPLES * BLOCKS * WIDTH)),
            dtype=np.uint8, count=SAMPLES * BLOCKS * WIDTH
        ).reshape(SAMPLES, BLOCKS, WIDTH)
        stats = metrics(sample)
        for name, (value, _) in stats.items():
            null_max[name].append(value)

    print("NEURON_EXPOSURE_CROSS_SQUEEZE_STATE_LEAKAGE_ATTACK")
    print(f"SAMPLES={SAMPLES} BLOCKS={BLOCKS} RATE_BITS={WIDTH} NEURONS={NEURONS} NULL_REPLICATES={NULL_REPLICATES}")
    print("RATE_LAYOUT=128_NEURON_BITS_PLUS_128_TOPOLOGY_BITS")
    print("UNIQUE_EXPOSED_NEURON_VECTORS=" + ",".join(map(str, unique_per_block)))
    print("MEAN_ADJACENT_SQUEEZE_NEURON_HAMMING=" + ",".join(f"{x:.3f}" for x in mean_transition))
    for name, (value, loc) in actual_stats.items():
        vals = sorted(null_max[name])
        q95 = vals[int(0.95 * (len(vals) - 1))]
        print(f"CLASS={name} actual_max_abs_corr={value:.5f} location={loc} null_q95={q95:.5f} null_max={vals[-1]:.5f} ratio={value/q95:.3f}")
    exceeded = [name for name, (value, _) in actual_stats.items()
                if value > sorted(null_max[name])[int(0.95 * (len(null_max[name]) - 1))]]
    print("RESULT=" + ("CANDIDATE_CROSS_SQUEEZE_LEAKAGE" if exceeded else "NO_CROSS_SQUEEZE_LINEAR_LEAKAGE_ABOVE_NULL"))
    print("NOTE=The neuron register is directly exposed as part of the public rate; only excess exploitable correlation is being tested.")


if __name__ == "__main__":
    main()
