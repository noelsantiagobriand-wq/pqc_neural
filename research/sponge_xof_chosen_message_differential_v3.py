"""Chosen-message differential attack against the sponge XOF interface.

For random 32-byte messages, flip selected message bits and compare all six
256-bit squeeze blocks. Under a random-function model, paired outputs for
distinct messages have an approximately uniform XOR difference. We measure
per-block Hamming weights, maximum coordinate bias, and cross-block
same-coordinate correlations, with a matched independent-bit null.

This is a statistical chosen-input screen, not a proof or a state-recovery
attack. The seed is deliberately independent of the earlier multi-squeeze
screen.
"""
from __future__ import annotations

import random
import numpy as np

from pqc_neural.sponge_v3 import neural_sponge_xof, RATE_BYTES

SAMPLES = 128
BLOCKS = 6
NULL_REPLICATES = 128
WIDTH = RATE_BYTES * 8
ACTUAL_SEED = 0xD1FF3A71C0DE2027
NULL_SEED = 0x91A7B10C5EED4401
MESSAGE_BITS = (0, 63, 127, 255)


def stream_bits(message: bytes) -> np.ndarray:
    stream = neural_sponge_xof(message, BLOCKS * RATE_BYTES, domain=b"xof-chosen-differential")
    return np.unpackbits(np.frombuffer(stream, dtype=np.uint8), bitorder="little").reshape(BLOCKS, WIDTH)


def metrics(matrix: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int, int], float]:
    # matrix shape: samples x blocks x bits; entries are XOR-difference bits.
    weights = matrix.sum(axis=2)
    bias = np.abs(matrix.mean(axis=0) - 0.5)
    max_bias_flat = int(np.argmax(bias))
    block, bit = np.unravel_index(max_bias_flat, bias.shape)
    max_corr = -1.0
    location = (-1, -1, -1)
    for a in range(BLOCKS):
        xa = matrix[:, a, :].astype(np.float64)
        xa -= xa.mean(axis=0)
        for b in range(a + 1, BLOCKS):
            xb = matrix[:, b, :].astype(np.float64)
            xb -= xb.mean(axis=0)
            denom = np.sqrt((xa * xa).sum(axis=0) * (xb * xb).sum(axis=0))
            numerator = (xa * xb).sum(axis=0)
            corr = np.zeros(WIDTH)
            valid = denom > 0
            corr[valid] = np.abs(numerator[valid] / denom[valid])
            idx = int(corr.argmax())
            if float(corr[idx]) > max_corr:
                max_corr = float(corr[idx])
                location = (a, b, idx)
    return weights.mean(axis=0), float(bias.max()), (int(block), int(bit), max_bias_flat), max_corr


def null_matrix(rng: random.Random) -> np.ndarray:
    return np.fromiter(
        (rng.getrandbits(1) for _ in range(SAMPLES * BLOCKS * WIDTH)),
        dtype=np.uint8,
        count=SAMPLES * BLOCKS * WIDTH,
    ).reshape(SAMPLES, BLOCKS, WIDTH)


def main() -> None:
    actual_rng = random.Random(ACTUAL_SEED)
    null_rng = random.Random(NULL_SEED)
    print("SPONGE_XOF_CHOSEN_MESSAGE_DIFFERENTIAL_ATTACK")
    print(f"SAMPLES={SAMPLES} BLOCKS={BLOCKS} BITS_PER_BLOCK={WIDTH} NULL_REPLICATES={NULL_REPLICATES}")
    print(f"INDEPENDENT_ACTUAL_SEED={ACTUAL_SEED:#x}")

    for message_bit in MESSAGE_BITS:
        delta = 1 << message_bit
        matrix = np.empty((SAMPLES, BLOCKS, WIDTH), dtype=np.uint8)
        for i in range(SAMPLES):
            message = actual_rng.getrandbits(256).to_bytes(32, "little")
            changed = (int.from_bytes(message, "little") ^ delta).to_bytes(32, "little")
            matrix[i] = stream_bits(message) ^ stream_bits(changed)

        mean_weights, max_bias, bias_location, max_corr = metrics(matrix)
        null_biases = []
        null_corrs = []
        null_weight_means = []
        for _ in range(NULL_REPLICATES):
            null = null_matrix(null_rng)
            nw, nb, _, nc = metrics(null)
            null_weight_means.append(float(nw.mean()))
            null_biases.append(nb)
            null_corrs.append(nc)

        bias_q95 = float(np.quantile(null_biases, 0.95))
        corr_q95 = float(np.quantile(null_corrs, 0.95))
        weight_null_mean = float(np.mean(null_weight_means))
        print(
            f"DELTA_MESSAGE_BIT={message_bit} "
            f"block_mean_weights={','.join(f'{x:.2f}' for x in mean_weights)} "
            f"overall_mean={float(mean_weights.mean()):.3f} "
            f"null_mean={weight_null_mean:.3f} "
            f"max_bias={max_bias:.5f} bias_location=(block={bias_location[0]},bit={bias_location[1]}) "
            f"null_bias_q95={bias_q95:.5f} "
            f"max_cross_block_corr={max_corr:.5f} corr_location={bias_location if False else 'see-correlation-stat'} "
            f"null_corr_q95={corr_q95:.5f}"
        )


if __name__ == "__main__":
    main()
