import hashlib
import hmac
import secrets
import numpy as np

P = 257
N = 48
RATE = 16
ROUNDS = 10
NONCE_BYTES = 16
TAG_BYTES = 32
BLOCK_BYTES = 32

_BASE = np.array([(i * 19 + 7) % P or 1 for i in range(N)], dtype=np.int64)
_CIRC = np.array([np.roll(_BASE, r) for r in range(N)], dtype=np.int64)
MIX_MATRICES = tuple(np.roll(_CIRC, r * 5, axis=0) for r in range(ROUNDS))
ROUND_CONSTANTS = tuple(
    np.array([(r * 73 + n * 41 + (r ^ n) * 19 + 17) % P
              for n in range(N)], dtype=np.int64)
    for r in range(ROUNDS)
)

def _hkdf(ikm, salt, info, length):
    if not ikm:
        raise ValueError("Key material must not be empty")
    prk = hmac.new(salt or bytes(hashlib.sha256().digest_size),
                   ikm, hashlib.sha256).digest()
    output = bytearray()
    previous = b""
    counter = 1
    while len(output) < length:
        previous = hmac.new(prk, previous + info + bytes([counter]),
                            hashlib.sha256).digest()
        output.extend(previous)
        counter += 1
        if counter > 255:
            raise ValueError("HKDF output too long")
    return bytes(output[:length])

def _uniform_field_elements(seed, count):
    # Rejection sampling from 16-bit integers; 65535 is the only rejected value.
    out = []
    counter = 0
    while len(out) < count:
        material = _hkdf(seed, b"NeuralSponge-v2-field",
                         b"field-sampling" + counter.to_bytes(4, "big"), 64)
        for i in range(0, len(material), 2):
            value = int.from_bytes(material[i:i + 2], "big")
            if value < 65535:
                out.append(value % P)
                if len(out) == count:
                    break
        counter += 1
    return np.array(out, dtype=np.int64)

def _initial_state(key, nonce, purpose):
    seed = _hkdf(key, nonce, b"NeuralSponge-v2/" + purpose, 32)
    return _uniform_field_elements(seed, N)

def _permute(state):
    s = np.asarray(state, dtype=np.int64).copy()
    for r in range(ROUNDS):
        acc = (MIX_MATRICES[r] @ s + ROUND_CONSTANTS[r]) % P
        s = (acc * acc % P * acc) % P
    return s

def _absorb_block(state, block):
    if len(block) != RATE:
        raise ValueError("Absorption block must contain exactly 16 field elements")
    state[:RATE] = (state[:RATE] + np.asarray(block, dtype=np.int64)) % P
    return _permute(state)

def _absorb_frame(state, frame_type, data):
    # Injective frame: one-byte type, 64-bit length, payload, 256 delimiter.
    if not 0 <= frame_type <= 255:
        raise ValueError("Invalid frame type")
    framed = bytes([frame_type]) + len(data).to_bytes(8, "big") + data
    values = list(framed)
    values.append(256)
    while len(values) % RATE:
        values.append(0)
    for off in range(0, len(values), RATE):
        state = _absorb_block(state, values[off:off + RATE])
    return state

def _squeeze(state, length):
    out = bytearray()
    while len(out) < length:
        # Exact, injective encoding: every field element is represented by uint16.
        out.extend(np.asarray(state[:RATE], dtype="<u2").tobytes())
        if len(out) < length:
            state = _permute(state)
    return bytes(out[:length])

def neural_sponge_hash(data_bytes, out_bytes=32, domain_tag=0):
    data = bytes(data_bytes)
    if not isinstance(out_bytes, int) or out_bytes < 0:
        raise ValueError("out_bytes must be a non-negative integer")
    if not isinstance(domain_tag, int) or not 0 <= domain_tag <= 255:
        raise ValueError("domain_tag must be an integer from 0 to 255")
    domain = bytes([domain_tag])
    state = _initial_state(b"NeuralSponge-v2-public-hash", b"\x00" * NONCE_BYTES,
                           b"hash/" + domain)
    state = _absorb_frame(state, 1, data)
    return _squeeze(state, out_bytes)

def _encrypt_with_nonce(key_bytes, plaintext_str, header_str, nonce):
    key = bytes(key_bytes)
    if not key:
        raise ValueError("Key must not be empty")
    if len(nonce) != NONCE_BYTES:
        raise ValueError("Nonce must be exactly 16 bytes")
    plaintext = plaintext_str.encode("utf-8")
    header = header_str.encode("utf-8")
    state = _initial_state(key, nonce, b"aead")
    state = _absorb_frame(state, 2, nonce)
    state = _absorb_frame(state, 3, header)
    ciphertext = bytearray()

    for counter, off in enumerate(range(0, len(plaintext), BLOCK_BYTES)):
        chunk = plaintext[off:off + BLOCK_BYTES]
        state[0] = (state[0] + (counter & 0xFFFF)) % P
        state[1] = (state[1] + ((counter >> 16) & 0xFFFF)) % P
        state = _permute(state)
        stream = _squeeze(state.copy(), len(chunk))
        encrypted = bytes(a ^ b for a, b in zip(chunk, stream))
        ciphertext.extend(encrypted)

        for pos in range(0, len(encrypted), RATE):
            part = encrypted[pos:pos + RATE]
            values = list(part)
            values.append(256)
            values.extend([0] * (RATE - len(values)))
            state = _absorb_block(state, values)

    state = _absorb_frame(state, 4, len(ciphertext).to_bytes(8, "big"))
    state = _permute(state)
    tag = np.asarray(state[:16], dtype="<u2").tobytes()
    return {
        "version": 2,
        "header": header_str,
        "nonce": nonce.hex(),
        "ciphertext": ciphertext.hex(),
        "tag": tag.hex(),
    }

def encrypt_message(key_bytes, plaintext_str, header_str=""):
    nonce = secrets.token_bytes(NONCE_BYTES)
    return _encrypt_with_nonce(key_bytes, plaintext_str, header_str, nonce)

def decrypt_message(key_bytes, packet):
    if packet.get("version") != 2:
        raise ValueError("Unsupported packet version")
    try:
        nonce = bytes.fromhex(packet["nonce"])
        ciphertext = bytes.fromhex(packet["ciphertext"])
        supplied_tag = bytes.fromhex(packet["tag"])
        header_str = packet["header"]
        header = header_str.encode("utf-8")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Malformed packet") from exc
    if len(nonce) != NONCE_BYTES or len(supplied_tag) != TAG_BYTES:
        raise ValueError("Malformed packet")

    key = bytes(key_bytes)
    if not key:
        raise ValueError("Key must not be empty")
    state = _initial_state(key, nonce, b"aead")
    state = _absorb_frame(state, 2, nonce)
    state = _absorb_frame(state, 3, header)
    plaintext = bytearray()

    for counter, off in enumerate(range(0, len(ciphertext), BLOCK_BYTES)):
        chunk = ciphertext[off:off + BLOCK_BYTES]
        state[0] = (state[0] + (counter & 0xFFFF)) % P
        state[1] = (state[1] + ((counter >> 16) & 0xFFFF)) % P
        state = _permute(state)
        stream = _squeeze(state.copy(), len(chunk))
        plaintext.extend(a ^ b for a, b in zip(chunk, stream))

        for pos in range(0, len(chunk), RATE):
            part = chunk[pos:pos + RATE]
            values = list(part)
            values.append(256)
            values.extend([0] * (RATE - len(values)))
            state = _absorb_block(state, values)

    state = _absorb_frame(state, 4, len(ciphertext).to_bytes(8, "big"))
    state = _permute(state)
    expected_tag = np.asarray(state[:16], dtype="<u2").tobytes()

    if not hmac.compare_digest(supplied_tag, expected_tag):
        raise ValueError("Authentication failed")
    return plaintext.decode("utf-8")
