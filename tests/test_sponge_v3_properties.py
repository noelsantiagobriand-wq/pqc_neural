import hashlib
import os
import random
import unittest
from collections import Counter

from pqc_neural.sponge_v3 import (
    ADDRESS_BITS, DEGREE, EDGE_COUNT, NEURONS, RATE_BYTES, STATE_BITS,
    STATE_BYTES, TOPOLOGY_BITS, _MASK_HALF, _MASK_TOPOLOGY, _rewire,
    _unrewire, _permute_int, _invert_int, neural_permute,
    neural_permute_inverse, neural_sponge_hash, neural_sponge_xof,
    _source, _apply_neuron_layer, _frame, _feistel_f,
    _round_constant, _HALF_BITS, REWIRE_ROUNDS,
)
from reference_sponge_v3 import permute as reference_permute, neuron_layer as reference_neuron_layer


def bit_count(x):
    return x.bit_count()



class FeistelStructureTests(unittest.TestCase):
    @staticmethod
    def core(a, b, c, d):
        return a ^ d ^ (b & c) ^ (a & d) ^ (c & d)

    def test_local_boolean_core_truth_table_and_walsh_spectrum(self):
        values = []
        for x in range(16):
            a, b, c, d = ((x >> 3) & 1, (x >> 2) & 1,
                          (x >> 1) & 1, x & 1)
            values.append(self.core(a, b, c, d))
        self.assertEqual(sum(values), 10)
        spectrum = []
        for mask in range(16):
            total = 0
            for x, value in enumerate(values):
                total += 1 if value == ((mask & x).bit_count() & 1) else -1
            spectrum.append(total)
        self.assertEqual(sorted(abs(x) for x in spectrum), [4] * 16)

    def test_each_round_uses_four_distinct_rotated_input_bits(self):
        for r in range(REWIRE_ROUNDS):
            shifts = ((17 + 11*r) % _HALF_BITS,
                      (43 + 7*r) % _HALF_BITS,
                      (91 + 13*r) % _HALF_BITS,
                      (137 + 17*r) % _HALF_BITS)
            self.assertEqual(len(set(shifts)), 4)

    def test_production_round_function_matches_local_boolean_core(self):
        for r in range(REWIRE_ROUNDS):
            shifts = ((17 + 11*r) % _HALF_BITS,
                      (43 + 7*r) % _HALF_BITS,
                      (91 + 13*r) % _HALF_BITS,
                      (137 + 17*r) % _HALF_BITS)
            for output_bit in (0, 37, _HALF_BITS - 1):
                source_positions = tuple((output_bit - s) % _HALF_BITS for s in shifts)
                self.assertEqual(len(set(source_positions)), 4)
                constant = (_round_constant(r) |
                            (_round_constant(r + 29) << 128))
                for x in range(16):
                    a, b, cbit, d = ((x >> 3) & 1, (x >> 2) & 1,
                                     (x >> 1) & 1, x & 1)
                    right = sum(bit << pos for bit, pos in zip(
                        (a, b, cbit, d), source_positions))
                    actual = (_feistel_f(right, 0, r) >> output_bit) & 1
                    expected = self.core(a, b, cbit, d) ^ ((constant >> output_bit) & 1)
                    self.assertEqual(actual, expected)


class KnownAnswerTests(unittest.TestCase):
    def test_permutation_known_answers(self):
        vectors = (
            (0, "f9d593304c931ce52458cadd430600d84e6dd1c2da693dcf95e5da62f09d6c3a"),
            ((1 << STATE_BITS) - 1, "bb024a3fa505c6f4373e0775c4e8950a66a0171242a502cf027eda1d11a7b0b5"),
            (1 << (STATE_BITS - 1), "598ce748e6044c8f738a947d642d0ea5db2222e442365b215f625e4d5ee007fb"),
            (int("10" * (STATE_BITS // 2), 2), "9b037d476e889eff9b992ecf32182ddde8bea369f8a83a18065651935278eb4f"),
        )
        for state, expected in vectors:
            output = _permute_int(state).to_bytes(STATE_BYTES, "little")
            self.assertEqual(hashlib.sha256(output).hexdigest(), expected)

    def test_sponge_known_answers(self):
        vectors = (
            (b"", b"hash", "f858d53d4634e04c6b84cb8ff197d036014f8b51c479a58bc794eba44c52ac02"),
            (b"abc", b"hash", "e3568d8d8235356009057d934b09becc99dadc1aaf754beaed5147cbb438e02d"),
            (b"abc", b"other", "6f330a384667ada59c417864f48796e44fabfc5c63f8b29751ee369b0fb3d779"),
        )
        for message, domain, expected in vectors:
            self.assertEqual(neural_sponge_hash(message, domain=domain).hex(), expected)


class IndependentReferenceTests(unittest.TestCase):
    def test_reference_neuron_layer_matches_production(self):
        rng = random.Random(20261231)
        for _ in range(250):
            neurons = rng.getrandbits(NEURONS)
            topology = rng.getrandbits(TOPOLOGY_BITS)
            self.assertEqual(
                _apply_neuron_layer(neurons, topology),
                reference_neuron_layer(neurons, topology),
            )

    def test_reference_full_permutation_matches_production(self):
        rng = random.Random(314159)
        states = [
            0,
            (1 << STATE_BITS) - 1,
            1,
            1 << (STATE_BITS - 1),
            int("10" * (STATE_BITS // 2), 2),
            int("01" * (STATE_BITS // 2), 2),
        ]
        states.extend(rng.getrandbits(STATE_BITS) for _ in range(8))
        for state in states:
            with self.subTest(state_hex=hex(state)[:34]):
                self.assertEqual(_permute_int(state), reference_permute(state))


class RewiringPropertyTests(unittest.TestCase):
    def test_feistel_rewire_inverse_many_states(self):
        rng = random.Random(20261231)
        for _ in range(250):
            topology = rng.getrandbits(TOPOLOGY_BITS)
            neurons = rng.getrandbits(NEURONS)
            self.assertEqual(_unrewire(_rewire(topology, neurons), neurons), topology)

    def test_feistel_inverse_on_edge_cases(self):
        cases = [
            (0, 0),
            (_MASK_TOPOLOGY, 0),
            (0, (1 << NEURONS) - 1),
            (_MASK_TOPOLOGY, (1 << NEURONS) - 1),
            (int("10" * (TOPOLOGY_BITS // 2), 2), int("01" * (NEURONS // 2), 2)),
        ]
        for topology, neurons in cases:
            self.assertEqual(_unrewire(_rewire(topology, neurons), neurons), topology)

    def test_rewiring_depends_on_neuron_state(self):
        rng = random.Random(77)
        changed = 0
        for _ in range(30):
            topology = rng.getrandbits(TOPOLOGY_BITS)
            n1 = rng.getrandbits(NEURONS)
            n2 = n1 ^ (1 << rng.randrange(NEURONS))
            changed += _rewire(topology, n1) != _rewire(topology, n2)
        self.assertEqual(changed, 30)

    def test_source_extraction_is_strictly_seven_bits(self):
        rng = random.Random(2026)
        for _ in range(5000):
            topology = rng.getrandbits(TOPOLOGY_BITS)
            target = rng.randrange(NEURONS)
            slot = rng.randrange(DEGREE)
            source = _source(topology, target, slot)
            self.assertGreaterEqual(source, 0)
            self.assertLess(source, NEURONS)

    def test_neuron_layer_is_not_inert(self):
        rng = random.Random(2027)
        changed = []
        for _ in range(100):
            neurons = rng.getrandbits(NEURONS)
            topology = rng.getrandbits(TOPOLOGY_BITS)
            updated = _apply_neuron_layer(neurons, topology)
            changed.append((neurons ^ updated).bit_count())
        self.assertGreater(sum(changed) / len(changed), 20)
        self.assertGreater(min(changed), 0)

    def test_connection_addresses_remain_seven_bit_values(self):
        rng = random.Random(88)
        topology = _rewire(rng.getrandbits(TOPOLOGY_BITS), rng.getrandbits(NEURONS))
        addresses = [(topology >> (i * ADDRESS_BITS)) & 127 for i in range(EDGE_COUNT)]
        self.assertEqual(len(addresses), NEURONS * DEGREE)
        self.assertTrue(all(0 <= address < NEURONS for address in addresses))

    def test_address_change_statistics(self):
        rng = random.Random(99)
        changed_addresses = []
        changed_bits = []
        for _ in range(20):
            topology = rng.getrandbits(TOPOLOGY_BITS)
            neurons = rng.getrandbits(NEURONS)
            result = _rewire(topology, neurons)
            changed_addresses.append(sum(
                ((topology >> (i * 7)) & 127) != ((result >> (i * 7)) & 127)
                for i in range(EDGE_COUNT)
            ))
            changed_bits.append(bit_count(topology ^ result))
        self.assertGreater(sum(changed_addresses) / len(changed_addresses), EDGE_COUNT * 0.90)
        self.assertGreater(sum(changed_bits) / len(changed_bits), TOPOLOGY_BITS * 0.40)
        print("ADDRESS_CHANGE mean={:.2f}/512 min={} max={}".format(
            sum(changed_addresses) / len(changed_addresses),
            min(changed_addresses), max(changed_addresses)))
        print("TOPOLOGY_BIT_FLIPS mean={:.2f}/3584".format(
            sum(changed_bits) / len(changed_bits)))


class PermutationPropertyTests(unittest.TestCase):
    def test_full_permutation_inverse_random_states(self):
        rng = random.Random(20261230)
        for _ in range(40):
            state = rng.getrandbits(STATE_BITS)
            self.assertEqual(_invert_int(_permute_int(state)), state)

    def test_full_permutation_inverse_structured_states(self):
        states = [
            0,
            (1 << STATE_BITS) - 1,
            1,
            1 << (STATE_BITS - 1),
            int("10" * (STATE_BITS // 2), 2),
            int("01" * (STATE_BITS // 2), 2),
        ]
        for state in states:
            self.assertEqual(_invert_int(_permute_int(state)), state)

    def test_no_collisions_in_random_sample(self):
        rng = random.Random(101)
        inputs = [rng.getrandbits(STATE_BITS) for _ in range(100)]
        outputs = [_permute_int(x) for x in inputs]
        self.assertEqual(len(set(outputs)), len(outputs))

    def test_byte_api_matches_integer_api(self):
        state = os.urandom(STATE_BYTES)
        expected = _permute_int(int.from_bytes(state, "little")).to_bytes(STATE_BYTES, "little")
        self.assertEqual(neural_permute(state), expected)
        self.assertEqual(neural_permute_inverse(expected), state)

    def test_single_bit_differential_statistics(self):
        rng = random.Random(1234)
        base = rng.getrandbits(STATE_BITS)
        base_out = _permute_int(base)
        neuron_distances = []
        topology_distances = []
        for bit in rng.sample(range(NEURONS), 32):
            neuron_distances.append(bit_count(base_out ^ _permute_int(base ^ (1 << bit))))
        for bit in rng.sample(range(NEURONS, STATE_BITS), 32):
            topology_distances.append(bit_count(base_out ^ _permute_int(base ^ (1 << bit))))
        n_mean = sum(neuron_distances) / len(neuron_distances)
        t_mean = sum(topology_distances) / len(topology_distances)
        print("ONE_BIT_AVALANCHE neuron mean={:.2f}/3712 range={}..{}".format(
            n_mean, min(neuron_distances), max(neuron_distances)))
        print("ONE_BIT_AVALANCHE topology mean={:.2f}/3712 range={}..{}".format(
            t_mean, min(topology_distances), max(topology_distances)))
        self.assertGreater(n_mean, STATE_BITS * 0.20)
        self.assertGreater(t_mean, STATE_BITS * 0.20)

    def test_input_validation(self):
        with self.assertRaises(TypeError):
            neural_permute("x")
        with self.assertRaises(ValueError):
            neural_permute(bytes(STATE_BYTES - 1))
        with self.assertRaises(TypeError):
            neural_permute_inverse("x")


class SpongeInterfaceTests(unittest.TestCase):
    def test_hash_determinism_and_domain_separation(self):
        self.assertEqual(neural_sponge_hash(b"abc"), neural_sponge_hash(b"abc"))
        self.assertNotEqual(neural_sponge_hash(b"abc", domain=b"hash"),
                            neural_sponge_hash(b"abc", domain=b"other"))
        self.assertNotEqual(neural_sponge_hash(b"ab", domain=b"c"),
                            neural_sponge_hash(b"a", domain=b"bc"))

    def test_xof_prefix_and_lengths(self):
        short = neural_sponge_xof(b"prefix test", 32)
        long = neural_sponge_xof(b"prefix test", 96)
        self.assertEqual(short, long[:32])
        self.assertEqual(len(neural_sponge_xof(b"", 0)), 0)
        self.assertEqual(len(neural_sponge_xof(b"x", 257)), 257)

    def test_rate_boundary_messages(self):
        for length in (0, 1, RATE_BYTES - 1, RATE_BYTES, RATE_BYTES + 1,
                       2 * RATE_BYTES - 1, 2 * RATE_BYTES, 2 * RATE_BYTES + 1):
            msg = bytes((i * 13 + 7) & 255 for i in range(length))
            digest = neural_sponge_hash(msg)
            self.assertEqual(len(digest), 32)
            self.assertEqual(digest, neural_sponge_hash(msg))

    def test_frame_encoding_is_unambiguous_and_exact(self):
        self.assertEqual(
            _frame(b"abc", b"hash"),
            b"PQCN-SELF-REWIRING-SPONGE-V3.1" + bytes((0, 4)) + b"hash" +
            (3).to_bytes(8, "big") + b"abc",
        )
        self.assertNotEqual(_frame(b"ab", b"c"), _frame(b"a", b"bc"))

    def test_byte_api_rejects_wrong_state_lengths_and_types(self):
        for bad in ("", bytearray(STATE_BYTES), memoryview(bytes(STATE_BYTES)), None):
            with self.subTest(value_type=type(bad).__name__):
                with self.assertRaises(TypeError):
                    neural_permute(bad)
                with self.assertRaises(TypeError):
                    neural_permute_inverse(bad)
        for bad in (b"", bytes(STATE_BYTES - 1), bytes(STATE_BYTES + 1)):
            with self.subTest(length=len(bad)):
                with self.assertRaises(ValueError):
                    neural_permute(bad)
                with self.assertRaises(ValueError):
                    neural_permute_inverse(bad)

    def test_integer_permutation_rejects_invalid_values(self):
        for bad in (-1, 1 << STATE_BITS, True, 1.0, "0"):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(ValueError):
                    _permute_int(bad)
                with self.assertRaises(ValueError):
                    _invert_int(bad)

    def test_length_and_type_validation(self):
        with self.assertRaises(TypeError):
            neural_sponge_hash("not bytes")
        with self.assertRaises(TypeError):
            neural_sponge_xof(b"x", 2.5)
        with self.assertRaises(ValueError):
            neural_sponge_xof(b"x", -1)
        with self.assertRaises(ValueError):
            neural_sponge_hash(b"x", domain=b"")
        with self.assertRaises(ValueError):
            neural_sponge_hash(b"x", domain=b"d" * 256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
