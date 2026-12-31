"""Full 24-round permutation differential screen against a random-permutation null.

For fixed one-bit input differences, sample random 3712-bit base states and
measure Hamming weights of P(x) XOR P(x XOR delta). The reference is the
Binomial(3712, 1/2) approximation for a random permutation on this large
state space. This is a screening experiment, not a proof or full sponge attack.
"""
from __future__ import annotations

import math
import random
from statistics import mean, stdev

from pqc_neural.sponge_v3 import STATE_BITS, _MASK_STATE, _permute_int

SAMPLES = 512
WIDTH = STATE_BITS
NULL_MEAN = WIDTH / 2
NULL_SD = math.sqrt(WIDTH / 4)


def families():
    return {
        "neuron_bit_0": 1 << 0,
        "neuron_bit_63": 1 << 63,
        "neuron_bit_127": 1 << 127,
        "topology_bit_0": 1 << 128,
        "topology_bit_middle": 1 << (128 + (STATE_BITS - 128) // 2),
        "topology_bit_last": 1 << (STATE_BITS - 1),
    }


def run_family(name: str, delta: int, rng: random.Random):
    weights = []
    for _ in range(SAMPLES):
        x = rng.getrandbits(WIDTH) & _MASK_STATE
        y = x ^ delta
        px = _permute_int(x)
        py = _permute_int(y)
        weights.append((px ^ py).bit_count())

    observed_mean = mean(weights)
    observed_sd = stdev(weights)
    sem = observed_sd / math.sqrt(SAMPLES)
    # Include the random-permutation null's own sampling variance.
    null_sem = NULL_SD / math.sqrt(SAMPLES)
    combined_se = math.sqrt(sem * sem + null_sem * null_sem)
    z = (observed_mean - NULL_MEAN) / combined_se
    print(
        f"FAMILY={name} samples={SAMPLES} "
        f"mean_weight={observed_mean:.3f}/{WIDTH} "
        f"sd={observed_sd:.3f} min={min(weights)} max={max(weights)} "
        f"random_perm_mean={NULL_MEAN:.3f} random_perm_sd={NULL_SD:.3f} "
        f"mean_gap={observed_mean - NULL_MEAN:+.3f} "
        f"combined_se_z={z:+.3f}"
    )


def main():
    rng = random.Random(0x24F011D1)
    print("FULL_24_ROUND_PERMUTATION_DIFFERENTIAL_SCREEN")
    print(
        f"STATE_BITS={WIDTH} ROUNDS=24 SAMPLES_PER_FAMILY={SAMPLES} "
        f"RANDOM_PERM_NULL_MEAN={NULL_MEAN:.3f} "
        f"RANDOM_PERM_NULL_SD={NULL_SD:.3f}"
    )
    for name, delta in families().items():
        run_family(name, delta, rng)


if __name__ == "__main__":
    main()
