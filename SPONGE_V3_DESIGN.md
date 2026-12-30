# Sponge v3 design status

## Purpose

Version 3 replaces the hand-designed finite-field permutation in v2 with
standardized SHAKE256 (FIPS 202) for the cryptographic sponge backend.
The module provides domain-separated hashing/XOF, HMAC-SHA3-256-based
keyed PRF and MAC operations, and an HKDF-style key derivation interface.

This is an intentional security reset, not a claim that the v2 construction
has been repaired or that a novel permutation has been proven secure.

## Security boundary

- SHAKE256 is the unkeyed sponge primitive.
- HMAC-SHA3-256 is used for keyed PRF/MAC operations.
- Key derivation uses HMAC-SHA3-256 extract/expand with explicit context.
- Domains and message lengths are encoded unambiguously.
- MAC verification uses constant-time comparison.
- This module does not implement AEAD. Do not use a hash or MAC as a
  substitute for authenticated encryption.
- This module does not make the custom KEM or UOV signature scheme secure.
  Those constructions require separate analysis and parameter validation.

## Why v3 does not retain the v2 round function as its security backend

The v2 permutation is a custom 48-element finite-field construction.
Invertibility and statistical tests do not establish pseudorandom-permutation
security. There is no established security reduction or public cryptanalysis
supporting its use for real secrets. Keeping it as the production backend
would repeat the central unsupported assumption of v2.

The finite-field design can remain as a separate experimental research
candidate, but it must not be used for key generation, encryption, or
authentication until it has survived independent cryptanalysis.

## API

- `sponge_hash(data, out_bytes=32, domain=b"hash")`
- `sponge_xof(data, out_bytes, domain=b"xof")`
- `sponge_prf(key, data, out_bytes=32, domain=b"prf")`
- `sponge_kdf(ikm, out_bytes=32, salt=b"", info=b"")`
- `sponge_mac(key, data, tag_bytes=32, domain=b"mac")`
- `verify_sponge_mac(key, data, tag, domain=b"mac")`

All inputs are bytes. Keys for keyed operations must be at least 32 bytes.
MAC tags are 16–32 bytes. The XOF output limit is 1 MiB per call.

## Status

Research prototype. The standardized primitives are established, but the
integration into the full PQC suite, protocol review, dependency policy,
test coverage, and independent review remain necessary. Do not claim that
the complete suite is NIST Level 1 or otherwise certified.
