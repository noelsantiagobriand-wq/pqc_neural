import os
import numpy as np
from .sponge import P, neural_sponge_hash

V_NEURONS = 64
O_NEURONS = 44
TOTAL_N = V_NEURONS + O_NEURONS
_INV_LUT = np.array([0] + [pow(x, P - 2, P) for x in range(1, P)], dtype=np.int64)

def _rand_f251(shape):
    n = int(np.prod(shape))
    return (np.frombuffer(os.urandom(n * 4), dtype=np.uint32).reshape(shape) % P).astype(np.int64)

def _gauss_f251(M, cols):
    n = M.shape[0]
    for col in range(n):
        nz = np.flatnonzero(M[col:, col])
        if nz.size == 0:
            return None
        piv = col + nz[0]
        if piv != col:
            M[[col, piv]] = M[[piv, col]]
        M[col] = (M[col] * _INV_LUT[M[col, col]]) % P
        factors = M[:, col].copy()
        factors[col] = 0
        nz_rows = np.flatnonzero(factors)
        if nz_rows.size:
            M[nz_rows] = (M[nz_rows] - np.outer(factors[nz_rows], M[col])) % P
    return M[:, cols:]

def _rand_invertible(n):
    eye = np.eye(n, dtype=np.int64)
    while True:
        S = _rand_f251((n, n))
        inv = _gauss_f251(np.hstack([S, eye]), n)
        if inv is not None:
            return S, inv

def uov_keygen():
    S, S_inv = _rand_invertible(TOTAL_N)
    F = _rand_f251((O_NEURONS, TOTAL_N, TOTAL_N))
    F[:, V_NEURONS:, V_NEURONS:] = 0
    P_pub = np.einsum("ai,kab,bj->kij", S, F, S) % P
    F_vv = F[:, :V_NEURONS, :V_NEURONS]
    F_vo = (F[:, :V_NEURONS, V_NEURONS:] + np.transpose(F[:, V_NEURONS:, :V_NEURONS], (0, 2, 1))) % P
    return P_pub, (S_inv, F_vv, F_vo)

def uov_sign(sk, msg_bytes):
    S_inv, F_vv, F_vo = sk
    target = np.frombuffer(neural_sponge_hash(msg_bytes, O_NEURONS, 7), dtype=np.uint8).astype(np.int64) % P
    while True:
        v = _rand_f251((V_NEURONS,))
        b = (target - (np.einsum("i,kij,j->k", v, F_vv, v) % P)) % P
        A = np.einsum("i,kio->ko", v, F_vo) % P
        o = _gauss_f251(np.hstack([A, b.reshape(-1, 1)]), O_NEURONS)
        if o is not None:
            return (S_inv @ np.concatenate([v, o[:, 0]])) % P

def uov_verify(pk, msg_bytes, sig):
    target = np.frombuffer(neural_sponge_hash(msg_bytes, O_NEURONS, 7), dtype=np.uint8).astype(np.int64) % P
    return np.array_equal(np.einsum("i,kij,j->k", sig, pk, sig) % P, target)