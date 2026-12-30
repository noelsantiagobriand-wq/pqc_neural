"""Version 3 cryptographic sponge interface.

The production backend is SHAKE256 (FIPS 202), not the experimental
finite-field permutation from v2. This module deliberately does not claim
that a new permutation has been cryptographically validated.
"""
from __future__ import annotations

import hashlib
import hmac

_MAGIC = b"PQCN-SPONGE-V3\x00"
_HASH_NAME = b"SHAKE256"
_PRF_NAME = b"HMAC-SHA3-256"
_HASH_MAX_OUTPUT = 1 << 20
_PRF_MAX_OUTPUT = 255 * 32


def _frame(domain: bytes, data: bytes) -> bytes:
    if not isinstance(domain, bytes) or not domain or len(domain) > 255:
        raise ValueError("domain must be 1..255 bytes")
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    return (
        _MAGIC
        + bytes([len(_HASH_NAME)])
        + _HASH_NAME
        + bytes([len(domain)])
        + domain
        + len(data).to_bytes(8, "big")
        + data
    )


def sponge_xof(data: bytes, out_bytes: int, domain: bytes = b"xof") -> bytes:
    """Domain-separated SHAKE256 XOF."""
    if not isinstance(out_bytes, int) or isinstance(out_bytes, bool):
        raise TypeError("out_bytes must be an integer")
    if not 0 <= out_bytes <= _HASH_MAX_OUTPUT:
        raise ValueError("out_bytes outside supported range")
    return hashlib.shake_256(_frame(domain, data)).digest(out_bytes)


def sponge_hash(data: bytes, out_bytes: int = 32, domain: bytes = b"hash") -> bytes:
    """Domain-separated SHAKE256 hash."""
    return sponge_xof(data, out_bytes, domain)


def _hmac(key: bytes, message: bytes) -> bytes:
    return hmac.new(key, message, hashlib.sha3_256).digest()


def sponge_prf(key: bytes, data: bytes, out_bytes: int = 32,
               domain: bytes = b"prf") -> bytes:
    """Keyed, domain-separated PRF using HMAC-SHA3-256 counter expansion."""
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("key must contain at least 32 bytes")
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    if not isinstance(domain, bytes) or not domain or len(domain) > 255:
        raise ValueError("domain must be 1..255 bytes")
    if not isinstance(out_bytes, int) or isinstance(out_bytes, bool):
        raise TypeError("out_bytes must be an integer")
    if not 0 <= out_bytes <= _PRF_MAX_OUTPUT:
        raise ValueError("out_bytes outside supported range")

    prefix = (
        b"PQCN-SPONGE-V3-PRF\x00"
        + bytes([len(_PRF_NAME)])
        + _PRF_NAME
        + bytes([len(domain)])
        + domain
        + len(data).to_bytes(8, "big")
        + data
    )
    blocks = []
    previous = b""
    for counter in range(1, (out_bytes + 31) // 32 + 1):
        previous = _hmac(key, previous + prefix + bytes([counter]))
        blocks.append(previous)
    return b"".join(blocks)[:out_bytes]


def sponge_kdf(ikm: bytes, out_bytes: int = 32, salt: bytes = b"",
               info: bytes = b"") -> bytes:
    """HKDF-style extract/expand with HMAC-SHA3-256."""
    if not isinstance(ikm, bytes) or not ikm:
        raise ValueError("ikm must be non-empty bytes")
    if not isinstance(salt, bytes) or not isinstance(info, bytes):
        raise TypeError("salt and info must be bytes")
    if not isinstance(out_bytes, int) or isinstance(out_bytes, bool):
        raise TypeError("out_bytes must be an integer")
    if not 0 <= out_bytes <= _PRF_MAX_OUTPUT:
        raise ValueError("out_bytes outside supported range")

    prk = _hmac(salt if salt else bytes(32), ikm)
    result = bytearray()
    previous = b""
    for counter in range(1, (out_bytes + 31) // 32 + 1):
        previous = _hmac(
            prk,
            previous + b"PQCN-SPONGE-V3-KDF\x00"
            + len(info).to_bytes(4, "big") + info + bytes([counter])
        )
        result.extend(previous)
    return bytes(result[:out_bytes])


def sponge_mac(key: bytes, data: bytes, tag_bytes: int = 32,
               domain: bytes = b"mac") -> bytes:
    """Return a truncated HMAC-SHA3-256 authentication tag."""
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("key must contain at least 32 bytes")
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    if not isinstance(domain, bytes) or not domain or len(domain) > 255:
        raise ValueError("domain must be 1..255 bytes")
    if not isinstance(tag_bytes, int) or isinstance(tag_bytes, bool):
        raise TypeError("tag_bytes must be an integer")
    if not 16 <= tag_bytes <= 32:
        raise ValueError("tag_bytes must be between 16 and 32")
    message = (
        b"PQCN-SPONGE-V3-MAC\x00" + bytes([len(domain)]) + domain
        + len(data).to_bytes(8, "big") + data
    )
    return _hmac(key, message)[:tag_bytes]


def verify_sponge_mac(key: bytes, data: bytes, tag: bytes,
                      domain: bytes = b"mac") -> bool:
    """Constant-time MAC verification."""
    if not isinstance(tag, bytes) or not 16 <= len(tag) <= 32:
        return False
    try:
        expected = sponge_mac(key, data, len(tag), domain)
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, tag)
