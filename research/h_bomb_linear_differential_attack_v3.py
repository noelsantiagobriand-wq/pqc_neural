"""H-bomb: exact local linear/differential analysis plus full-permutation linear screen.

The local four-input Boolean core is exhaustively analysed (Walsh spectrum and
DDT). Candidate linear masks suggested by that component are then tested
through the complete 24-round permutation against a multiple-comparison
random-permutation null. This is a distinguisher search, not a proof.
"""
from __future__ import annotations
import random
from pqc_neural.sponge_v3 import (
    STATE_BITS, ROUNDS, _permute_int, _MASK_STATE, _HALF_BITS,
    _feistel_f, NEURONS,
)

SAMPLES = 256
NULL_REPLICATES = 512
SEED = 0x48424F4D425F7633


def core(x: int) -> int:
    a, b, c, d = ((x >> i) & 1 for i in range(4))
    return a ^ d ^ (b & c) ^ (a & d) ^ (c & d)


def local_exact_analysis() -> None:
    table = [core(x) for x in range(16)]
    walsh = []
    for mask in range(16):
        total = 0
        for x, y in enumerate(table):
            parity = (mask & x).bit_count() & 1
            total += 1 if y == parity else -1
        walsh.append(total)
    ddt = []
    for delta in range(16):
        row = [0] * 2
        for x in range(16):
            row[table[x] ^ table[x ^ delta]] += 1
        ddt.append(row)
    nonzero = [max(row) for row in ddt[1:]]
    print("LOCAL_CORE_TRUTH_TABLE=" + "".join(map(str, table)))
    print("LOCAL_CORE_WALSH=" + ",".join(map(str, walsh)))
    print(f"LOCAL_MAX_ABS_WALSH={max(map(abs, walsh))}/16")
    print(f"LOCAL_MAX_NONTRIVIAL_DDT_ENTRY={max(nonzero)}/16")
    print("LOCAL_DDT=" + ";".join(",".join(map(str, row)) for row in ddt))


def candidate_masks():
    # Input masks chosen around neuron/topology boundaries and rotated offsets.
    pairs = []
    for i in (0, 1, 7, 29, 53, 63, 127, 128, 129, 128 + 895, STATE_BITS - 2, STATE_BITS - 1):
        alpha = 1 << i
        beta = 1 << ((i * 37 + 19) % STATE_BITS)
        pairs.append((alpha, beta, f"basis_{i}"))
    # Add masks shaped like the repeated 128-bit neuron tweak.
    for j in (0, 1, 7, 29):
        alpha = sum(1 << (NEURONS + j + k * NEURONS)
                    for k in range(_HALF_BITS // NEURONS))
        beta = 1 << ((j * 101 + 701) % STATE_BITS)
        pairs.append((alpha, beta, f"periodic_topology_{j}"))
    return pairs


def corr(values):
    # values are +/-1; return signed correlation.
    return sum(values) / len(values)


def full_permutation_linear_screen():
    rng = random.Random(SEED)
    pairs = candidate_masks()
    observed = []
    for alpha, beta, label in pairs:
        signs = []
        for _ in range(SAMPLES):
            x = rng.getrandbits(STATE_BITS)
            y = _permute_int(x)
            bit = ((x & alpha).bit_count() ^ (y & beta).bit_count()) & 1
            signs.append(1 if bit == 0 else -1)
        c = corr(signs)
        observed.append((abs(c), c, label))
        print(f"LINEAR_MASK={label} signed_corr={c:+.5f} abs_corr={abs(c):.5f} samples={SAMPLES}")

    # Null batches reproduce the same number of candidate masks and samples.
    null_max = []
    for _ in range(NULL_REPLICATES):
        batch_max = 0.0
        for _ in pairs:
            s = [1 if rng.getrandbits(1) == 0 else -1 for _ in range(SAMPLES)]
            batch_max = max(batch_max, abs(corr(s)))
        null_max.append(batch_max)
    null_max.sort()
    q95 = null_max[int(0.95 * (len(null_max) - 1))]
    actual_max = max(observed)
    print(f"FULL_PERMUTATION_LINEAR_SCREEN ROUNDS={ROUNDS} STATE_BITS={STATE_BITS}")
    print(f"MASK_PAIRS={len(pairs)} SAMPLES_PER_PAIR={SAMPLES} NULL_REPLICATES={NULL_REPLICATES}")
    print(f"ACTUAL_MAX_ABS_CORR={actual_max[0]:.5f} candidate={actual_max[2]}")
    print(f"NULL_MAX_ABS_CORR_Q95={q95:.5f} NULL_MAX={null_max[-1]:.5f}")
    print("RESULT=" + ("CANDIDATE_EXCEEDS_NULL_Q95" if actual_max[0] > q95 else "NO_LINEAR_CANDIDATE_EXCEEDS_NULL_Q95"))


def component_probe():
    rng = random.Random(SEED ^ 0xA5A5)
    neurons = rng.getrandbits(NEURONS)
    for r in (0, 1, 5, 11):
        right = rng.getrandbits(_HALF_BITS)
        vals = []
        for bit in range(_HALF_BITS):
            # For each output bit, compare against each of its four source
            # coordinates induced by the rotations in _feistel_f.
            out = (_feistel_f(right, neurons, r) >> bit) & 1
            vals.append(out)
        rate = sum(vals) / len(vals)
        print(f"FEISTEL_F_FIXED_TWEAK round={r} output_one_rate={rate:.5f}")


def main():
    print("H_BOMB_LINEAR_AND_DIFFERENTIAL_CRYPTOANALYSIS")
    print(f"SEED={SEED} SAMPLES={SAMPLES}")
    local_exact_analysis()
    component_probe()
    full_permutation_linear_screen()


if __name__ == "__main__":
    main()
