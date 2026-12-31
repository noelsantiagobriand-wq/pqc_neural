# Self-Rewiring Neural Sponge v3 — research prototype

## Core idea

The defining feature is a network whose connectivity changes as a deterministic
function of its neuron state. Both neuron values and connection bits belong to
the permutation state. This preserves the self-rewiring idea rather than
replacing it with a fixed-connectivity neural network.

## State and topology

- 128 binary neurons.
- Four candidate incoming connections per neuron (512 mutable edge bits).
- Total permutation state: 640 bits (80 bytes).
- Candidate source offsets: 1, 7, 29, and 53 modulo 128.
- 24 rounds; 32-byte sponge rate and 384-bit nominal capacity.

The candidate-edge slots provide a fixed address space for connections. Their
bits determine which connections are active in a given round. The active
topology evolves during permutation execution.

## Reversible round

For each round, in order:

1. XOR a fixed public round constant into the neuron register.
2. For each neuron, apply topology-controlled Toffoli gates. A gate targeting
   neuron i uses two of its four candidate source neurons as controls and is
   enabled when both corresponding connection bits are set.
3. Rewire: toggle each candidate edge (i, source) when both endpoint neuron
   bits are 1.

The neuron layer is a sequence of Toffoli gates, each self-inverse. Its inverse
is the same gates in reverse order. The rewiring layer is A ^= H(x) while x
is unchanged, so it is also self-inverse. Round constants are XORs and hence
self-inverse. Therefore the full state transition is bijective; the inverse
routine reverses the rounds and undoes these operations in reverse order.

## Sponge interface

The prototype provides a domain-separated byte-oriented sponge XOF/hash
interface. It is an experimental research object only. It is not wired into
the KEM, signature, encryption, or key derivation code.

## Security status — important

This design is **not established secure and is not established post-quantum
secure**. Reversibility proves only that the round function is a permutation.
It does not prove pseudorandomness, collision resistance, preimage resistance,
indifferentiability, or resistance to classical/quantum cryptanalysis.

The 384-bit nominal capacity gives only a generic bound under ideal-permutation
assumptions; it says nothing about structural attacks against this specific
construction. The restricted candidate-edge topology, simple AND-based
rewiring rule, low-degree Toffoli layer, and fixed offsets are all potential
attack surfaces. Do not use this prototype for real secrets or production
protocols.

## Initial validation

The unit tests check the implementation's inverse, deterministic output,
framing, XOF prefix consistency, and input validation. These are correctness
tests, not security tests. Further work must include structural analysis,
SAT/SMT and algebraic attacks, differential/linear analysis, reduced-round
experiments, and a quantum-aware security argument before making any PQC claim.
