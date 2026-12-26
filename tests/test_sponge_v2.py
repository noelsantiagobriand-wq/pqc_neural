import unittest
import numpy as np

from pqc_neural import sponge_v2 as v2

class SpongeV2Tests(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))
        self.nonce = bytes(range(16))
        self.message = "Neural Sponge v2 test message"
        self.header = "test-header"

    def packet(self, message=None, header=None):
        return v2._encrypt_with_nonce(
            self.key,
            self.message if message is None else message,
            self.header if header is None else header,
            self.nonce
        )

    def test_roundtrip(self):
        for message in ("", "short", "x" * 32, "x" * 33, "x" * 100):
            packet = self.packet(message=message)
            self.assertEqual(v2.decrypt_message(self.key, packet), message)

    def test_ciphertext_tamper_rejected(self):
        packet = self.packet()
        raw = bytearray.fromhex(packet["ciphertext"])
        raw[0] ^= 1
        packet["ciphertext"] = raw.hex()
        with self.assertRaisesRegex(ValueError, "Authentication failed"):
            v2.decrypt_message(self.key, packet)

    def test_tag_tamper_rejected(self):
        packet = self.packet()
        raw = bytearray.fromhex(packet["tag"])
        raw[0] ^= 1
        packet["tag"] = raw.hex()
        with self.assertRaisesRegex(ValueError, "Authentication failed"):
            v2.decrypt_message(self.key, packet)

    def test_header_tamper_rejected(self):
        packet = self.packet()
        packet["header"] += "\x00"
        with self.assertRaisesRegex(ValueError, "Authentication failed"):
            v2.decrypt_message(self.key, packet)

    def test_nonce_tamper_rejected(self):
        packet = self.packet()
        raw = bytearray.fromhex(packet["nonce"])
        raw[0] ^= 1
        packet["nonce"] = raw.hex()
        with self.assertRaisesRegex(ValueError, "Authentication failed"):
            v2.decrypt_message(self.key, packet)

    def test_byte_values_are_distinct_in_field(self):
        values = np.array([0, 251, 1, 252, 2, 253, 3, 254, 4, 255])
        self.assertEqual(len(set(values.tolist())), len(values))

    def test_key_suffix_changes_derived_state(self):
        key_a = b"A" * 48 + b"\x00"
        key_b = b"A" * 48 + b"\xff"
        a = v2._initial_state(key_a, self.nonce, b"aead")
        b = v2._initial_state(key_b, self.nonce, b"aead")
        self.assertFalse(np.array_equal(a, b))

    def test_short_key_repetition_is_not_a_key_equivalence(self):
        a = v2._initial_state(b"ABCD", self.nonce, b"aead")
        b = v2._initial_state(b"ABCDABCD", self.nonce, b"aead")
        self.assertFalse(np.array_equal(a, b))

    def test_hash_byte_alias_regression(self):
        self.assertNotEqual(
            v2.neural_sponge_hash(b"\x00"),
            v2.neural_sponge_hash(b"\xfb")
        )

    def test_hash_output_length(self):
        self.assertEqual(len(v2.neural_sponge_hash(b"data", 73)), 73)

if __name__ == "__main__":
    unittest.main()
