import hmac
import os
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper

P = 251
N = 48
ROUNDS = 10

_BASE = np.array([(i * 19 + 7) % P or 1 for i in range(N)], dtype=np.int64)
_CIRC = np.array([np.roll(_BASE, r) for r in range(N)], dtype=np.int64)
MIX_MATRICES = tuple(np.roll(_CIRC, r * 5, axis=0) for r in range(ROUNDS))
ROUND_CONSTANTS = tuple(
    np.array([(r * 73 + n * 41 + (r ^ n) * 19 + 17) % P for n in range(N)], dtype=np.int64)
    for r in range(ROUNDS)
)

MIX_ARR = np.ascontiguousarray(np.stack(MIX_MATRICES), dtype=np.int64)
RC_ARR = np.ascontiguousarray(np.stack(ROUND_CONSTANTS), dtype=np.int64)
_POW251 = np.array([P ** (7 - i) for i in range(8)], dtype=object)

@njit(cache=True)
def _run_rounds_jit(state, initial_state, mix_arr, rc_arr):
    s = state.copy()
    acc = np.empty(N, dtype=np.int64)
    for r in range(ROUNDS):
        m = mix_arr[r]
        rc = rc_arr[r]
        for i in range(N):
            total = rc[i]
            for j in range(N):
                total += m[i, j] * s[j]
            a = total % P
            acc[i] = a
        for i in range(N):
            a = acc[i]
            s[i] = (((a * a) % P * a) - initial_state[i]) % P
    return s

def permute_round(state, initial_state, round_idx):
    acc = (MIX_MATRICES[round_idx] @ state + ROUND_CONSTANTS[round_idx]) % P
    return (((acc * acc) % P * acc) - initial_state) % P

def _run_rounds(state, initial_state):
    return _run_rounds_jit(state, initial_state, MIX_ARR, RC_ARR)

def pack_base251_to_bytes(neurons_16):
    v0 = int(np.dot(neurons_16[:8].astype(object), _POW251)) & 0xFFFFFFFFFFFFFF
    v1 = int(np.dot(neurons_16[8:16].astype(object), _POW251)) & 0xFFFFFFFFFFFFFF
    return v0.to_bytes(7, "little") + v1.to_bytes(7, "little")

def neural_sponge_hash(data_bytes, out_bytes=32, domain_tag=0):
    p0 = np.array([(i * 29 + domain_tag * 53 + 7) % P for i in range(N)], dtype=np.int64)
    state = p0.copy()
    pad_len = 16 - (len(data_bytes) % 16)
    padded = data_bytes + b"\x80" + (b"\x00" * (pad_len - 1))
    padded = padded[:-1] + bytes([padded[-1] ^ 0x01])
    blocks = np.frombuffer(padded, dtype=np.uint8).reshape(-1, 16).astype(np.int64)
    for blk in blocks:
        state[:16] = (state[:16] + blk) % P
        state = _run_rounds(state, p0)
    out = bytearray()
    while len(out) < out_bytes:
        out.extend(pack_base251_to_bytes(state[:16]))
        if len(out) < out_bytes:
            state = _run_rounds(state, p0)
    return bytes(out[:out_bytes])

def _absorb_init(key_bytes, nonce, aad):
    k_arr = np.frombuffer(key_bytes, dtype=np.uint8).astype(np.int64)
    p0 = np.array([(k_arr[i % len(k_arr)] + i * 17) % P for i in range(N)], dtype=np.int64)
    state = p0.copy()
    state[:16] = (state[:16] + np.frombuffer(nonce, dtype=np.uint8)) % P
    if aad:
        for i in range(0, len(aad), 16):
            chunk = np.frombuffer(aad[i:i + 16], dtype=np.uint8).astype(np.int64)
            state[:len(chunk)] = (state[:len(chunk)] + chunk) % P
            if len(chunk) == 16:
                state = _run_rounds(state, p0)
    return _run_rounds(state, p0), p0

def encrypt_message(key_bytes, plaintext_str, header_str=""):
    nonce = os.urandom(16)
    pt = plaintext_str.encode("utf-8")
    state, p0 = _absorb_init(key_bytes, nonce, header_str.encode("utf-8"))
    ct = bytearray()
    for ctr, off in enumerate(range(0, len(pt), 14)):
        chunk = pt[off:off + 14]
        state[0] = (state[0] + (ctr & 0xFF)) % P
        state[1] = (state[1] + ((ctr >> 8) & 0xFF)) % P
        state = _run_rounds(state, p0)
        ks = pack_base251_to_bytes(state[:16])[:len(chunk)]
        ct_chunk = bytes(a ^ b for a, b in zip(chunk, ks))
        ct.extend(ct_chunk)
        c_arr = np.frombuffer(ct_chunk, dtype=np.uint8).astype(np.int64)
        state[:len(c_arr)] = (state[:len(c_arr)] + c_arr) % P
    state = _run_rounds(state, p0)
    tag = pack_base251_to_bytes(state[:16])
    return {"header": header_str, "nonce": nonce.hex(), "ciphertext": ct.hex(), "tag": tag.hex()}

def decrypt_message(key_bytes, packet):
    nonce = bytes.fromhex(packet["nonce"])
    ct = bytes.fromhex(packet["ciphertext"])
    tag = bytes.fromhex(packet["tag"])
    state, p0 = _absorb_init(key_bytes, nonce, packet["header"].encode("utf-8"))
    pt = bytearray()
    for ctr, off in enumerate(range(0, len(ct), 14)):
        chunk = ct[off:off + 14]
        state[0] = (state[0] + (ctr & 0xFF)) % P
        state[1] = (state[1] + ((ctr >> 8) & 0xFF)) % P
        state = _run_rounds(state, p0)
        ks = pack_base251_to_bytes(state[:16])[:len(chunk)]
        pt.extend(a ^ b for a, b in zip(chunk, ks))
        c_arr = np.frombuffer(chunk, dtype=np.uint8).astype(np.int64)
        state[:len(c_arr)] = (state[:len(c_arr)] + c_arr) % P
    state = _run_rounds(state, p0)
    if not hmac.compare_digest(tag, pack_base251_to_bytes(state[:16])):
        raise ValueError("Authentication failed")
    return pt.decode("utf-8")
