# v3.1 structural audit — 2026-12-31

## Scope and limitations

This report records deterministic experiments against the committed v3.1
implementation. It characterizes diffusion and local Boolean structure. It is
not a security proof, a distinguisher, a key-recovery attack, or evidence of
post-quantum security. No production algorithm parameters or source code were
changed during these experiments.

Reproduce from the repository root:

```bash
python -m unittest discover -s tests -p "test_sponge_v3*.py" -v
PYTHONPATH=. python research/structural_audit_v3.py
PYTHONPATH=. python research/neuron_layer_audit_v3.py
```

CI run: [workflow run #23](https://github.com/noelsantiagobriand-wq/pqc_neural/actions/runs/52989935665).

## 1. Local Feistel Boolean function

For each output bit of the nonlinear part of F, with four distinct input bits:

`g(a,b,c,d) = a XOR d XOR (b AND c) XOR (a AND d) XOR (c AND d)`.

Exhaustive enumeration of its 16 inputs gives:

- Hamming weight: 10 (10 ones, 6 zeros).
- Walsh spectrum: `[-4,4,-4,4,4,-4,-4,4,4,4,4,4,4,4,-4,-4]`.
- Maximum absolute Walsh coefficient: 4.

Thus this is a four-variable bent Boolean function. It is not balanced; its output probability is 10/16 or 6/16 depending on the fixed XOR mask from the neuron tweak and round constant. This is a local property of F, not a distinguisher for the full permutation.

All four rotation offsets are distinct in every one of the 12 Feistel rounds.

## 2. Differential propagation through one Feistel rewiring

Experiment: 64 random topologies; for each topology, 64 single-bit flips
sampled independently from each input half; fixed random neuron tweak per
topology. This gives 4,096 differential samples for each input half at every
round. The same pairs were followed through all 12 Feistel rounds.

After round 12, mean total changed topology bits were:

| Input half | Mean output difference |
|---|---:|
| Left half | 1,379.34 / 3,584 |
| Right half | 1,566.27 / 3,584 |

These are below the 1,792-bit expectation for a random-looking difference.
The two input halves also behave differently. This is a useful warning about
the standalone 12-round rewiring map; it is not, by itself, an attack on the
full 24-outer-round permutation.

## 3. Sequential neuron layer

Experiment: 32 random topologies × 8 random neuron base states × 16 sampled
single-bit neuron differences = 4,096 samples.

- Mean output difference: 6.481 / 128 neuron bits.
- Observed range: 1..42 bits.

The layer has deliberately sparse local interactions and is not strongly
diffusive by itself.

Two degenerate topology families were checked on 64 random neuron states each:

1. All source addresses are zero.
2. Each target has all four source addresses equal to the same non-self neuron.

In both families the neuron layer is exactly the identity. For the second
family, each target receives six identical controlled toggles; six is even,
so they cancel. These are valid but highly structured topology states, not
evidence that random evolved topologies frequently enter these families.

For 256 random topologies, the averages were:

- 5.797 targets with at least one duplicate source address (out of 128).
- 4.102 self-references (out of 512 address slots).
- 3.9543 distinct source addresses per target (out of 4).

## 4. Full 24-outer-round permutation

Experiment: 4 random base states, with 32 sampled one-bit differences in the
neuron input half and 32 in the topology input half per base state. This gives
128 samples for each input class, tracked after every outer round.

After outer round 1:
- Neuron-bit input differences: mean 1,799.96 / 3,712.
- Topology-bit input differences: mean 1,550.97 / 3,712.

After outer round 2:
- Neuron-bit input differences: mean 1,851.98 / 3,712.
- Topology-bit input differences: mean 1,852.66 / 3,712.

At outer round 24:
- Neuron-bit input differences: mean 1,858.06 / 3,712.
- Topology-bit input differences: mean 1,858.31 / 3,712.

The full construction reaches approximately random-permutation average
Hamming distance quickly in this sample. That is a useful diffusion result,
but avalanche behavior does not rule out differential, linear, algebraic,
invariant-subspace, or other attacks.


## 5. Fixed-difference output-bit marginals

Four fixed input differences were tested against 128 random base states each:
neuron bit 0, neuron bit 63, topology bit 0, and the final topology bit.
For each difference, the audit measured the output Hamming-weight distribution,
each output bit's empirical toggle frequency, and the number of distinct
output differences.

| Fixed input difference | Mean output weight | Maximum output-bit bias |
|---|---:|---:|
| Neuron bit 0 | 1,851.15 | 0.1641 |
| Neuron bit 63 | 1,853.63 | 0.1641 |
| Topology bit 0 | 1,857.80 | 0.1641 |
| Final topology bit | 1,854.53 | 0.1484 |

All four differences produced 128 distinct output differences from 128 sampled
base states. The output-weight means are close to the 1,856 expectation for
a random-looking 3,712-bit output difference.

To interpret the maximum per-bit bias, a null calibration generated 500
independent random samples of 128 bits for each of 3,712 output positions.
The mean maximum absolute bias under this null was 0.1652; its empirical
95th percentile was 0.1875. All observed maxima were below that 95th
percentile. Thus these small experiments show no conspicuous per-bit marginal
bias for the four tested differences. They do not test higher-order
correlations, all possible input differences, or distinguishers using
structured combinations of output bits.

CI run: [workflow run #27](https://github.com/noelsantiagobriand-wq/pqc_neural/actions/runs/52990621927).


## 7. Restricted-subspace algebraic degree

The algebraic-degree audit exhaustively evaluated two 8-dimensional affine
subspaces, each containing 256 inputs, and computed the algebraic normal form
degree of all 3,712 output coordinates.

- Neuron subspace: selected input positions
  `[68, 22, 127, 47, 118, 0, 48, 4]`.
  Degree histogram for degrees 0..8:
  `[0, 0, 0, 0, 0, 0, 8, 1880, 1824]`.
- Topology subspace: selected input positions
  `[415, 1485, 1966, 2382, 2600, 2013, 2109, 984]`.
  Degree histogram for degrees 0..8:
  `[0, 0, 0, 0, 0, 0, 8, 1878, 1826]`.

Both profiles are close to the expected degree distribution of random
8-variable Boolean functions: approximately 50% degree 8, 49.8% degree 7,
and 0.2% degree 6. The observed mean degree was about 7.489 in both subspaces.

This indicates rapid algebraic-degree growth along these two sampled
8-variable subspaces. It does not determine the global algebraic degree in
3,712 variables, prove pseudorandomness, or rule out low-degree relations
that involve other structured combinations of variables.

CI run: [workflow run #30](https://github.com/noelsantiagobriand-wq/pqc_neural/actions/runs/52990874843).

## 8. Current interpretation

The component-level results are not uniform:

- The neuron layer alone has low average diffusion.
- A single 12-round Feistel rewiring has below-random sampled differential
  distance, with an asymmetry between its input halves.
- Their repeated, state-coupled composition reaches near-random average
  Hamming distance after two outer rounds in the tested samples.

The next research task should therefore target the *full round composition*,
not optimize an isolated avalanche score. In particular, investigate
differential distributions for fixed input differences across many base
states, algebraic degree growth of the sequential neuron layer, and whether
the neuron/topology coupling admits useful correlations or invariant
relations. Keep reduced-round experiments separate from claims about the
full 24-round construction.
