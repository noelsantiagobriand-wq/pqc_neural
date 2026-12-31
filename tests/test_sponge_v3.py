import os
import unittest

from pqc_neural.sponge_v3 import (
    STATE_BYTES, STATE_BITS, TOPOLOGY_BITS, neural_permute,
    neural_permute_inverse, neural_sponge_hash, neural_sponge_xof,
)


class SelfRewiringSpongeV3Tests(unittest.TestCase):
    def test_permutation_inverse(self):
        for _ in range(8):
            state = os.urandom(STATE_BYTES)
            self.assertEqual(neural_permute_inverse(neural_permute(state)), state)

    def test_inverse_then_forward(self):
        state = bytes((i * 37 + 11) & 255 for i in range(STATE_BYTES))
        self.assertEqual(neural_permute(neural_permute_inverse(state)), state)

    def test_state_layout(self):
        self.assertEqual(STATE_BITS, 3712)
        self.assertEqual(STATE_BYTES, 464)
        self.assertEqual(TOPOLOGY_BITS, 3584)
        with self.assertRaises(ValueError):
            neural_permute(bytes(STATE_BYTES - 1))

    def test_determinism_and_domain_separation(self):
        a = neural_sponge_hash(b"message")
        self.assertEqual(a, neural_sponge_hash(b"message"))
        self.assertNotEqual(a, neural_sponge_hash(b"message", domain=b"other"))
        self.assertNotEqual(neural_sponge_hash(b"ab", domain=b"c"),
                            neural_sponge_hash(b"a", domain=b"bc"))

    def test_xof_prefix(self):
        short = neural_sponge_xof(b"message", 32)
        long = neural_sponge_xof(b"message", 64)
        self.assertEqual(short, long[:32])

    def test_input_validation(self):
        with self.assertRaises(TypeError):
            neural_sponge_hash("not bytes")
        with self.assertRaises(ValueError):
            neural_sponge_xof(b"x", -1)
        with self.assertRaises(ValueError):
            neural_sponge_hash(b"x", domain=b"")


if __name__ == "__main__":
    unittest.main()
