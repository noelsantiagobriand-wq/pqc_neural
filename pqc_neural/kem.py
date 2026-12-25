import hmac
import os
import numpy as np
from .sponge import neural_sponge_hash

Q = 3329
RING_N = 256
MOD_K = 2
NOISE_BOUND = 1

def _negacyclic_mat(poly):
    idx = np.arange(RING_N)
    diff = idx[:, None] - idx[None, :]
    signs = np.where(diff < 0, -1, 1)
    return (poly[diff % RING_N] * signs) % Q

def _expand_module_a(seed_a):
    raw = np.frombuffer(neural_sponge_hash(seed_a, MOD_K * MOD_K * RING_N * 2, 0), dtype=np.uint16)
    polys = (raw % Q).astype(np.int64).reshape(MOD_K, MOD_K, RING_N)
    return [[_negacyclic_mat(polys[i, j]) for j in range(MOD_K)] for i in range(MOD_K)]

def _small_polys(count):
    raw = np.frombuffer(os.urandom(count * RING_N), dtype=np.uint8).reshape(count, RING_N)
    return ((raw % (2 * NOISE_BOUND + 1)).astype(np.int64) - NOISE_BOUND) % Q

def _det_noise(seed):
    stream = np.frombuffer(neural_sponge_hash(seed, (MOD_K * 2 + 1) * RING_N, 1), dtype=np.uint8)
    vals = ((stream % (2 * NOISE_BOUND + 1)).astype(np.int64) - NOISE_BOUND) % Q
    r = vals[:MOD_K * RING_N].reshape(MOD_K, RING_N)
    e1 = vals[MOD_K * RING_N:2 * MOD_K * RING_N].reshape(MOD_K, RING_N)
    e2 = vals[2 * MOD_K * RING_N:]
    return r, e1, e2

def _mod_mat_vec(A_mats, vecs, transpose=False):
    out = np.zeros((MOD_K, RING_N), dtype=np.int64)
    for i in range(MOD_K):
        for j in range(MOD_K):
            M = A_mats[j][i] if transpose else A_mats[i][j]
            out[i] = (out[i] + M @ vecs[j]) % Q
    return out

def _mod_dot(u_vecs, v_vecs):
    acc = np.zeros(RING_N, dtype=np.int64)
    for i in range(MOD_K):
        acc = (acc + _negacyclic_mat(u_vecs[i]) @ v_vecs[i]) % Q
    return acc

def _lwe_enc(A_mats, t_vecs, msg, seed):
    r, e1, e2 = _det_noise(seed)
    bits = np.unpackbits(np.frombuffer(msg, dtype=np.uint8), bitorder="little").astype(np.int64)
    u = (_mod_mat_vec(A_mats, r, transpose=True) + e1) % Q
    v = (_mod_dot(t_vecs, r) + e2 + bits * (Q // 2)) % Q
    return u.astype(np.uint16).tobytes(), v.astype(np.uint16).tobytes()

def fo_kem_keygen():
    seed_a = os.urandom(32)
    A_mats = _expand_module_a(seed_a)
    s = _small_polys(MOD_K)
    e = _small_polys(MOD_K)
    t = (_mod_mat_vec(A_mats, s) + e) % Q
    t_bytes = t.astype(np.uint16).tobytes()
    pk = (seed_a, t_bytes)
    pk_hash = neural_sponge_hash(seed_a + t_bytes, 32, 2)
    return pk, (s, os.urandom(32), pk_hash, A_mats, t)

def fo_kem_encapsulate(pk):
    seed_a, t_bytes = pk
    A_mats = _expand_module_a(seed_a)
    t = np.frombuffer(t_bytes, dtype=np.uint16).reshape(MOD_K, RING_N).astype(np.int64)
    m = os.urandom(32)
    pk_hash = neural_sponge_hash(seed_a + t_bytes, 32, 2)
    g = neural_sponge_hash(m + pk_hash, 64, 3)
    u_b, v_b = _lwe_enc(A_mats, t, m, g[32:])
    ct_hash = neural_sponge_hash(u_b + v_b, 32, 4)
    return (u_b, v_b), neural_sponge_hash(g[:32] + ct_hash, 32, 5)

def fo_kem_decapsulate(sk, ct):
    s, z, pk_hash, A_mats, t = sk
    u_b, v_b = ct
    u = np.frombuffer(u_b, dtype=np.uint16).reshape(MOD_K, RING_N).astype(np.int64)
    v = np.frombuffer(v_b, dtype=np.uint16).astype(np.int64)
    noisy = (v - _mod_dot(s, u)) % Q
    dist = np.minimum(np.abs(noisy - (Q // 2)), Q - np.abs(noisy - (Q // 2)))
    m_p = np.packbits((dist <= (Q // 4)).astype(np.uint8), bitorder="little").tobytes()
    g_p = neural_sponge_hash(m_p + pk_hash, 64, 3)
    u_c, v_c = _lwe_enc(A_mats, t, m_p, g_p[32:])
    ct_hash = neural_sponge_hash(u_b + v_b, 32, 4)
    ok = hmac.compare_digest(u_b, u_c) and hmac.compare_digest(v_b, v_c)
    return neural_sponge_hash((g_p[:32] if ok else z) + ct_hash, 32, 5 if ok else 6)
