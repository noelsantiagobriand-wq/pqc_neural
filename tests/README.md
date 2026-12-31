# v3.1 tests

Run the v3.1 tests from the repository root with:

```bash
python -m pip install numpy
python -m unittest discover -s tests -p "test_sponge_v3*.py" -v
```

The test suite checks:
- Feistel rewiring inverse properties.
- 7-bit source-address extraction and active neuron updates.
- Full permutation inverse properties on random and structured states.
- Random-sample output collision checks.
- One-bit differential/avalanche behavior.
- Sponge domain framing, rate boundaries, and XOF prefix behavior.

These are implementation and basic statistical sanity checks, not a cryptographic security proof.
