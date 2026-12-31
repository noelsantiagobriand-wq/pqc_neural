# v3.1 research audits

These scripts characterize the experimental v3.1 construction. They are
research diagnostics, not security proofs or cryptanalytic breaks.

Run from the repository root:

```bash
PYTHONPATH=. python research/structural_audit_v3.py
PYTHONPATH=. python research/neuron_layer_audit_v3.py
PYTHONPATH=. python research/fixed_delta_audit_v3.py
PYTHONPATH=. python research/algebraic_degree_audit_v3.py
```

- `structural_audit_v3.py`: exact four-variable Feistel-core Walsh spectrum,
  sampled differential propagation through the 12-round rewiring map, and
  diffusion across the 24 outer rounds.
- `neuron_layer_audit_v3.py`: degenerate topology families, source-address
  statistics, and single-layer neuron differential behavior.
- `fixed_delta_audit_v3.py`: output-difference marginals for four fixed input
  differences, with a random-bit null calibration for maximum per-bit bias.
- `algebraic_degree_audit_v3.py`: exhaustive algebraic normal-form degree
  profiles on two sampled 8-variable affine subspaces.

See [the dated structural audit](STRUCTURAL_AUDIT_V3_1_2026-12-31.md) for
methods, measured results, and interpretation limits.
