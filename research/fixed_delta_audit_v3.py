"""Fixed-input-difference audit of the complete v3.1 permutation.

For each fixed delta, sample random base states and inspect the output XOR
difference distribution. This is a preliminary differential diagnostic only.
"""
from __future__ import annotations

import random

from pqc_neural.sponge_v3 import STATE_BITS, _permute_int


def audit_delta(delta, samples=128, seed=20261231):
    rng = random.Random(seed)
    bit_counts = [0] * STATE_BITS
    weights = []
    differences = set()
    for _ in range(samples):
        base = rng.getrandbits(STATE_BITS)
        difference = _permute_int(base) ^ _permute_int(base ^ delta)
        weights.append(difference.bit_count())
        differences.add(difference)
        bits = difference
        while bits:
            lowest = bits & -bits
            bit_counts[lowest.bit_length() - 1] += 1
            bits ^= lowest
    probabilities = [count / samples for count in bit_counts]
    biases = [abs(p - 0.5) for p in probabilities]
    return {
        "samples": samples,
        "mean_weight": sum(weights) / samples,
        "min_weight": min(weights),
        "max_weight": max(weights),
        "max_bit_bias": max(biases),
        "bits_bias_over_0_15": sum(bias > 0.15 for bias in biases),
        "distinct_differences": len(differences),
    }



def null_max_bias(samples=128, trials=500, seed=8675309):
    rng = random.Random(seed)
    maxima = []
    for _ in range(trials):
        maximum = 0.0
        for _ in range(STATE_BITS):
            count = rng.getrandbits(samples).bit_count()
            maximum = max(maximum, abs(count / samples - 0.5))
        maxima.append(maximum)
    maxima.sort()
    return sum(maxima) / len(maxima), maxima[int(0.95 * (len(maxima) - 1))]

def main():
    deltas = {
        "neuron_bit_0": 1 << 0,
        "neuron_bit_63": 1 << 63,
        "topology_bit_0": 1 << 128,
        "topology_bit_last": 1 << (STATE_BITS - 1),
    }
    null_mean, null_p95 = null_max_bias()
    print("NULL_MAX_BIT_BIAS_MEAN={:.4f} P95={:.4f} samples=128 trials=500".format(
        null_mean, null_p95))
    for index, (name, delta) in enumerate(deltas.items()):
        result = audit_delta(delta, seed=20261231 + index)
        print(
            "FIXED_DELTA={} samples={} mean_weight={:.2f}/{} "
            "range={}..{} max_output_bit_bias={:.4f} "
            "bits_bias_over_0_15={} distinct_differences={}".format(
                name, result["samples"], result["mean_weight"], STATE_BITS,
                result["min_weight"], result["max_weight"],
                result["max_bit_bias"], result["bits_bias_over_0_15"],
                result["distinct_differences"],
            )
        )


if __name__ == "__main__":
    main()
