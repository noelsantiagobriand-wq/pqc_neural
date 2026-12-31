# Self-Rewiring Neural Sponge v3.1 — research prototype

## Design change

The earlier v3 topology update merely toggled fixed candidate-edge bits. That
was not genuine rewiring. In v3.1 each connection stores a 7-bit source-neuron
address, so a topology update can redirect a connection to any of the 128
neurons.

## State

- 128 binary neuron values.
- 4 incoming source addresses per neuron.
- Each address is 7 bits; 512 addresses use 3584 bits.
- Total permutation state: 3712 bits (464 bytes).
- Sponge rate: 256 bits; nominal capacity: 3456 bits.
- 24 outer rounds and 12 Feistel rounds per topology update.

The topology is the full vector of source addresses. Duplicate sources and
self-addresses are representable. Self-addresses are ignored by the neuron
update to keep its Toffoli operations reversible.

## Neuron update

For each target neuron, each pair among its four source addresses defines a
Toffoli gate. If both controls differ from the target, the target bit is
toggled when both control bits are one. Gates are applied in a fixed order.
The inverse applies exactly the same gates in reverse order.

## Self-rewiring update

The 3584-bit topology is split into two 1792-bit halves and transformed by a
12-round Feistel network. Its round function combines rotations, nonlinear
AND terms, fixed round constants, and a repeated expansion of the current
128-bit neuron vector. The neuron vector is the tweak for topology evolution.

A Feistel network is invertible regardless of whether its round function is
invertible. The inverse processes rounds in reverse order. Thus, for fixed
neuron state, the topology update is bijective.

## Complete outer round

1. XOR a public round constant into the neuron vector.
2. Update neurons using the current source-address topology.
3. Rewire all source addresses using the state-tweaked Feistel network.

The inverse undoes these steps in reverse order. This establishes bijectivity
of the implemented state transition, subject to correctness of the code.

## Security status

This is an experimental design, not a secure or post-quantum-secure primitive.
The larger state and more complex rewiring do not establish security. The
Feistel round function is custom and unreviewed; the fixed rotations, repeated
neuron tweak, sparse neuron layer, and address structure may admit structural,
differential, algebraic, or invariant-based attacks. No security level should
be inferred from the nominal capacity.

The sponge interface is for experiments only. It is not integrated into the
KEM, signature, encryption, or key derivation code. Do not use it for real
secrets or production protocols.

## Required analysis

- Verify permutation/inverse over random and structured states.
- Test topology-address distribution and repeated-edge behavior.
- Search for fixed points, short cycles, invariant subspaces, and weak states.
- Analyse reduced-round differential and linear propagation.
- Attempt algebraic/SAT/SMT attacks on the rewiring and neuron layers.
- Compare against SHAKE256 as a benchmark, not as a security substitute.
- Obtain independent cryptanalysis before making any PQC claim.
