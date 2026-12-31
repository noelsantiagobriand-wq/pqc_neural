# v3.1 verification tests

Run from the repository root:

```bash
python -m pip install numpy
python -m unittest discover -s tests -p "test_sponge_v3*.py" -v
```

The suite includes:
- Fixed known-answer vectors for permutation outputs and sponge outputs.
- An independent reference model using a list-of-bits neuron register.
- Differential comparison of the reference and production neuron layer and full permutation.
- Feistel and full-permutation inverse properties.
- Structured states, source-address bounds, and active-neuron checks.
- Random-sample collision and one-bit diffusion sanity checks.
- Sponge framing, domain separation, rate-boundary messages, XOF prefix behavior,
  and invalid-input handling.

The reference model is intentionally simple and separate from the production
module. It is still a second implementation, not a formal proof or an external
cryptographic standard. The fixed vectors are regression checks, not security
evidence. Statistical tests and inverse tests do not establish resistance to
cryptanalysis.
