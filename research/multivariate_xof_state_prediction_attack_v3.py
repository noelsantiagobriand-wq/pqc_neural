"""Multivariate linear prediction attack on consecutive XOF squeeze blocks.

Train on seven public rate blocks and attempt to predict the eighth.
The held-out message set prevents measuring in-sample fit. A row-permuted
training-label null preserves the target block's marginal distribution.
This is a linear predictive attack only; failure does not rule out nonlinear
state recovery.
"""
from __future__ import annotations
import random
import numpy as np
from pqc_neural.sponge_v3 import neural_sponge_xof, RATE_BYTES

SAMPLES = 1024
BLOCKS = 8
TRAIN = 768
NULL_REPLICATES = 128
WIDTH = RATE_BYTES * 8
SEED = 0x51A7E5EED202701


def main():
    rng = random.Random(SEED)
    data = np.empty((SAMPLES, BLOCKS, WIDTH), dtype=np.float64)
    for i in range(SAMPLES):
        message = rng.getrandbits(256).to_bytes(32, "little")
        raw = neural_sponge_xof(message, BLOCKS * RATE_BYTES,
                                domain=b"multivariate-state-prediction")
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8),
                             bitorder="little")
        data[i] = bits.reshape(BLOCKS, WIDTH)

    # Seven complete rate blocks are public features; predict block eight.
    x = data[:, :BLOCKS - 1, :].reshape(SAMPLES, -1)
    y = data[:, BLOCKS - 1, :]
    x_mean = x[:TRAIN].mean(axis=0)
    y_mean = y[:TRAIN].mean(axis=0)
    x_train = x[:TRAIN] - x_mean
    x_test = x[TRAIN:] - x_mean
    y_train = y[:TRAIN] - y_mean
    y_test = y[TRAIN:] - y_mean

    # Dual ridge regression; invert the train Gram matrix once and reuse it
    # for all label-permutation null replicates.
    gram = (x_train @ x_train.T) / x_train.shape[1]
    cross = (x_test @ x_train.T) / x_train.shape[1]
    ridge = 0.25
    inverse = np.linalg.solve(
        gram + ridge * np.eye(TRAIN, dtype=np.float64),
        np.eye(TRAIN, dtype=np.float64)
    )

    def scores(pred):
        pred = pred - pred.mean(axis=0)
        target = y_test - y_test.mean(axis=0)
        denom = np.sqrt((pred * pred).sum(axis=0) *
                        (target * target).sum(axis=0))
        corr = np.zeros(WIDTH, dtype=np.float64)
        valid = denom > 0
        corr[valid] = (pred[:, valid] * target[:, valid]).sum(axis=0) / denom[valid]
        return float(np.mean(corr * corr)), float(np.max(np.abs(corr)))

    alpha = inverse @ y_train
    actual_mean_r2, actual_max_corr = scores(cross @ alpha)

    null_rng = random.Random(SEED ^ 0xBADC0FFEE)
    null_mean_r2 = []
    null_max_corr = []
    for _ in range(NULL_REPLICATES):
        order = list(range(TRAIN))
        null_rng.shuffle(order)
        permuted_y = y_train[order]
        pred = cross @ (inverse @ permuted_y)
        m, c = scores(pred)
        null_mean_r2.append(m)
        null_max_corr.append(c)

    q95_mean = float(np.quantile(null_mean_r2, 0.95))
    q95_max = float(np.quantile(null_max_corr, 0.95))
    print("MULTIVARIATE_XOF_STATE_PREDICTION_ATTACK")
    print(f"SAMPLES={SAMPLES} TRAIN={TRAIN} TEST={SAMPLES-TRAIN} "
          f"FEATURE_BITS={(BLOCKS-1)*WIDTH} TARGET_BITS={WIDTH} "
          f"NULL_REPLICATES={NULL_REPLICATES} RIDGE={ridge}")
    print(f"ACTUAL_MEAN_SQUARED_CORR={actual_mean_r2:.6f} "
          f"NULL_Q95={q95_mean:.6f} NULL_MAX={max(null_mean_r2):.6f}")
    print(f"ACTUAL_MAX_ABS_CORR={actual_max_corr:.6f} "
          f"NULL_Q95={q95_max:.6f} NULL_MAX={max(null_max_corr):.6f}")
    print("RESULT=" + (
        "PREDICTIVE_LINEAR_LEAKAGE_CANDIDATE"
        if actual_mean_r2 > q95_mean or actual_max_corr > q95_max
        else "NO_MULTIVARIATE_LINEAR_PREDICTION_ABOVE_NULL"
    ))


if __name__ == "__main__":
    main()
