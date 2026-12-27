# `pqc_neural`: Post-Quantum Cryptography Suite over $\mathbb{F}_{251}$
# Edit (27/12/2026): Several security issues have been found. We recommend not using this system until it has been re-worked.
## A post-quantum cryptographic suite based on divergent neural networks.
Published in [ietf](ietf.com) in [this link](https://www.ietf.org/archive/id/draft-briand-pqc-neural-00.html).

An experimental post-quantum cryptography suite built with Python & NumPy, targeting **NIST Level 1 (\(\ge 128\)-bit post-quantum security)**.

It is based on a novel (as far as I know) **48-Neuron Dense Cubic Spiking Sponge** operating over the prime field $\mathbb{F}_{251}$, providing domain-separated hashing, XOF key derivation, and Authenticated Encryption with Associated Data (AEAD), paired with a **CCA2-secure Ring-Module-LWE Key Encapsulation Mechanism (FO-KEM)** and an **Unbalanced Oil-and-Vinegar (UOV) Multivariate Quadratic Digital Signature**.

> **Disclaimer:** This repository is an academic research prototype designed for experimentation and benchmarking. It has not yet undergone public peer review and must not, under any circumstance, be used to protect sensitive real-world data.

## System Architecture

```text
+-----------------------------------------------------------------------------------+
|                         AUTHENTICATED PQC SESSION PROTOCOL                        |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  1. IDENTITY (UOV-MQ Signature over F_251)                                        |
|     Alice signs KEM ciphertext:  sig = S^(-1) * (Vinegar || Oil)   [108 Bytes]    |
|     Bob verifies quadratically:  sig^T * P_pub * sig == NeuralHash_7(ct)          |
|                                                                                   |
|  2. KEY EXCHANGE (Ring-Module-LWE FO-KEM over Z_3329[X]/(X^256 + 1))              |
|     Bob publishes:               pk = (seed_A, t = A*s + e)        [1.03 KB]      |
|     Alice encapsulates:          ct = (u, v), K = NeuralHash_5(...) [1.50 KB]     |
|     Bob decapsulates + FO check: Re-encrypts m' -> Rejects tampering silently     |
|                                                                                   |
|  3. ENCRYPTION & INTEGRITY (N=48 Dense Cubic Neural Sponge AEAD over F_251)       |
|     State: 48 Neurons (16 Rate [112-bit] + 32 Hidden Capacity [255.1-bit])        |
|     Round: S^(r+1) = ((M^(r) * S^(r) + RC^(r))^3 - S^(0)) mod 251  [10 Rounds]    |
|                                                                                   |
+-----------------------------------------------------------------------------------+
```

## Quickstart

### Prerequisites
* Python 3.10+
* NumPy (`pip install numpy`)
* Matplotlib (`pip install matplotlib`)

### Running the Demos
1. **End-to-End Handshake Demo:** Run `python demo.py`
2. **Live Two-Terminal Encrypted Chat:** Open two terminals in the project root directory—run `python bob_server.py` in the first, and `python alice_client.py` in the second.
3. **Benchmarks:** Run `python benchmark.py` to reproduce the latency, size, and throughput charts.

## Mathematical Specifications

### 1. Dense Cubic Neural Sponge ($\mathbb{F}_{251}^{48}$)
* **State Partition:** $N = 48$ neurons over $\mathbb{F}_{251}$ split into $r = 16$ rate neurons (packed via base-251 truncation into 14 unbiased bytes per block) and $c = 32$ hidden capacity neurons ($251^{32} \approx 2^{255.1}$ states, providing 127.5-bit quantum security against Grover's search).
* **Bijective Cubic Activation:** Because $\gcd(3, 250) = 1$, $x \mapsto x^3 \bmod 251$ is a strict bijection on $\mathbb{F}_{251}$, eliminating quadratic-residue bias.
* **Round Permutation ($R = 10$):**
  $$S^{(r+1)}_n = \left(\left(M^{(r)} S^{(r)} + RC^{(r)}\right)_n^3 - S^{(0)}_n\right) \bmod 251$$
  where $M^{(r)} \in \mathbb{F}_{251}^{48 \times 48}$ is a round-rotated dense circulant mixing matrix and $RC^{(r)}$ are asymmetric per-round constants.
* **Domain Separation:** Unique initial state tags (`domain_tag = 0..7`) isolate matrix expansion, LWE noise sampling, public-key hashing, Fujisaki-Okamoto key derivation, implicit rejection, and signature digests.

### 2. Ring-Module-LWE FO-KEM ($\mathcal{R}_{3329}^2$)
* Operates over $\mathcal{R}_q = \mathbb{Z}_{3329}[X]/(X^{256}+1)$ with rank $k = 2$ (effective dimension $512$) and bounded noise $\eta = 2$.
* Protected against Chosen-Ciphertext Attacks (**IND-CCA2**) via the Fujisaki-Okamoto transform with constant-time ciphertext re-encryption and implicit pseudorandom rejection.

### 3. Unbalanced Oil-and-Vinegar Signature ($\mathbb{F}_{251}$)
* Uses $V = 64$ Vinegar neurons and $O = 44$ Oil neurons ($108$ total variables) over $\mathbb{F}_{251}$.
* Public quadratic forms $P^{(k)} = S^\top F^{(k)} S \bmod 251$ mask the Oil-Oil zero submatrix, allowing the private key holder to sign via Gaussian elimination while verification evaluates $\sigma^\top P^{(k)} \sigma \equiv \text{NeuralHash}_7(M)_k \pmod{251}$.

## Performance Benchmarks (Python / NumPy)

### Handshake Latency & Artifact Sizes
| Operation | Latency | Artifact | Size |
| :--- | :---: | :--- | :---: |
| **UOV Keygen** *(offline)* | `5596.88 ms` | **UOV Public Key** | `501.19 KB` (`513,216 B`) |
| **KEM Keygen** *(offline)* | `358.15 ms` | **UOV Secret Key** | `308.39 KB` (`315,792 B`) |
| **KEM Encapsulate** | `12.38 ms` | **KEM Public Key** | `1.03 KB` (`1,056 B`) |
| **UOV Sign** | `3.72 ms` | **KEM Ciphertext** | `1.50 KB` (`1,536 B`) |
| **UOV Verify** | `2.29 ms` | **UOV Signature** | `0.11 KB` (`108 B`) |
| **KEM Decapsulate** | `6.99 ms` | **Shared Session Key** | `32 B` (`256 bits`) |
| **Total Online Handshake** | **`25.39 ms`** | | |

### Sponge AEAD Throughput
| Payload Size | Encrypt + MAC Tag | Decrypt + Verify |
| :--- | :---: | :---: |
| `64 B` | `282.4 KB/s` | `331.1 KB/s` |
| `256 B` | `471.7 KB/s` | `476.6 KB/s` |
| `1 KB` | `492.5 KB/s` | `430.6 KB/s` |
| `4 KB` | `547.6 KB/s` | `519.4 KB/s` |
| `16 KB` | `464.0 KB/s` | `471.6 KB/s` |
| `64 KB` | `489.2 KB/s` | `564.0 KB/s` |

## Cryptanalysis & Statistical Verification

1. **Statistical Randomness (28,000-Byte Sample):**
   * **Bit Balance:** `50.011%` ones (ideal: `50.000%`)
   * **1-Bit Key Avalanche:** `50.39%` output bits flipped (ideal: `50.00%`)
   * **Byte Uniformity ($\chi^2$):** `252.75` across 256 bins (ideal uniform window: `210–300`)
2. **Differential Trail Propagation ($15,000$ Trials):**
   * An earlier sparse 6-tap ring topology exhibited 100% zero-difference blind spots on unvisited neurons.
   * Upgrading to the $48 \times 48$ dense circulant matrix `MIX_MATRICES` collapsed single-neuron differential bias from 100% (Round 0) to `0.960%` (Round 1) and straight into the uniform noise floor ($1/251 \approx 0.398\%$) by **Round 2**—providing a **5x safety margin** over the 10-round schedule.
3. **SMT / Algebraic Solver Resistance (Microsoft Z3):**
   * Reduced-round known-plaintext key recovery (`N = 12`, `Rate = 4`) timed out across all tested rounds (`15.08s` at Round 1 escalating to `143.22s` at Round 4), confirming resistance against bit-blasting and nonlinear integer SMT solvers.
  
## Open Cryptanalysis Challenges

Think you can break `pqc_neural`? Community cryptanalysis are warmly encouraged! If you find a wwakness, please open a GitHub Issue or Pull Request with your write-up.

| Challenge Tier | Target Parameters | Goal | Suggested Attack Vectors |
| :--- | :--- | :--- | :--- |
| **Tier 1: Warm-Up** | `N = 12, Rate = 4, ROUNDS = 2` | Recover the hidden initial state $S^{(0)} \in \mathbb{F}_{251}^{12}$ from known-nonce outputs. | Gröbner basis (`F4`/`F5` in SageMath), relinearization, or interpolation over $\mathbb{F}_{251}$. |
| **Tier 2: Intermediate** | `N = 48, Rate = 16, ROUNDS = 3` | Distinguish squeezed keystream bytes from a true random oracle using fewer than $2^{24}$ queries. | Higher-order differential attacks, cube attacks, or zero-sum distinguishers. |
| **Tier 3: Full Sponge** | `N = 48, Rate = 16, ROUNDS = 10` | Recover the 256-bit secret key $K$ or forge a valid AEAD tag faster than $2^{128}$ quantum operations. | Algebraic degree analysis, rotational/invariant subspace search, or structural collisions. |
| **Tier 4: Asymmetric** | `UOV (V=64, O=44)` or `FO-KEM` | Forge a UOV signature over $\mathbb{F}_{251}$ or recover the LWE secret $\mathbf{s}$ without the trapdoor. | Kipnis-Shamir / reconciliation attacks, or BKZ lattice reduction. |
| **Tier 5: Owning** | Full recoverable plain-text  | Find a way to reliably recover plain-text even with the hardest parameters | Figure it out |


## License
Distributed under the **MIT License**. See `LICENSE` for more information.
