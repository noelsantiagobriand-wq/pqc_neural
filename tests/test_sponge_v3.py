import hashlib
import unittest

from pqc_neural.sponge_v3 import (
    sponge_hash, sponge_xof, sponge_prf, sponge_kdf,
    sponge_mac, verify_sponge_mac,
)


class SpongeV3Tests(unittest.TestCase):
    def test_hash_is_deterministic_and_framed(self):
        self.assertEqual(sponge_hash(b"abc"), sponge_hash(b"abc"))
        self.assertNotEqual(sponge_hash(b"ab", domain=b"c"), sponge_hash(b"a", domain=b"bc"))
        self.assertNotEqual(sponge_hash(b"abc", domain=b"hash"), sponge_hash(b"abc", domain=b"other"))

    def test_xof_prefix(self):
        short = sponge_xof(b"message", 32, b"test")
        long = sponge_xof(b"message", 64, b"test")
        self.assertEqual(short, long[:32])

    def test_backend_matches_sha3_shake(self):
        framed = (
            b"PQCN-SPONGE-V3\x00" + bytes([8]) + b"SHAKE256"
            + bytes([4]) + b"test" + (3).to_bytes(8, "big") + b"abc"
        )
        self.assertEqual(sponge_xof(b"abc", 48, b"test"),
                         hashlib.shake_256(framed).digest(48))

    def test_prf_and_kdf(self):
        key = bytes(range(32))
        self.assertEqual(sponge_prf(key, b"x"), sponge_prf(key, b"x"))
        self.assertNotEqual(sponge_prf(key, b"x"), sponge_prf(key, b"y"))
        self.assertEqual(len(sponge_kdf(b"input key material", 64)), 64)
        self.assertNotEqual(sponge_kdf(b"ikm", 32, info=b"a"),
                            sponge_kdf(b"ikm", 32, info=b"b"))

    def test_mac(self):
        key = bytes(range(32))
        tag = sponge_mac(key, b"message")
        self.assertTrue(verify_sponge_mac(key, b"message", tag))
        self.assertFalse(verify_sponge_mac(key, b"modified", tag))
        self.assertFalse(verify_sponge_mac(key, b"message", tag[:-1]))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            sponge_hash(b"x", -1)
        with self.assertRaises(ValueError):
            sponge_prf(b"short", b"x")
        with self.assertRaises(ValueError):
            sponge_mac(bytes(32), b"x", 8)


if __name__ == "__main__":
    unittest.main()
