import time
import matplotlib.pyplot as plt
import numpy as np
from pqc_neural import (
    decrypt_message,
    encrypt_message,
    fo_kem_decapsulate,
    fo_kem_encapsulate,
    fo_kem_keygen,
    uov_keygen,
    uov_sign,
    uov_verify,
)

def run_benchmarks():
    t0 = time.perf_counter()
    uov_pk, uov_sk = uov_keygen()
    t_uov_kg = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    kem_pk, kem_sk = fo_kem_keygen()
    t_kem_kg = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    kem_ct, k_alice = fo_kem_encapsulate(kem_pk)
    t_kem_enc = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    sig = uov_sign(uov_sk, kem_ct[0] + kem_ct[1])
    t_uov_sign = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    assert uov_verify(uov_pk, kem_ct[0] + kem_ct[1], sig)
    t_uov_ver = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    k_bob = fo_kem_decapsulate(kem_sk, kem_ct)
    t_kem_dec = (time.perf_counter() - t0) * 1000
    assert k_alice == k_bob

    latencies = {
        "UOV Keygen": t_uov_kg,
        "KEM Keygen": t_kem_kg,
        "KEM Encap": t_kem_enc,
        "UOV Sign": t_uov_sign,
        "UOV Verify": t_uov_ver,
        "KEM Decap": t_kem_dec,
    }

    sizes_kb = {
        "UOV Public Key": uov_pk.astype(np.uint8).nbytes / 1024,
        "UOV Secret Key": (uov_sk[0].nbytes + uov_sk[1].nbytes + uov_sk[2].nbytes) / (8 * 1024),
        "KEM Public Key": (len(kem_pk[0]) + len(kem_pk[1])) / 1024,
        "KEM Ciphertext": (len(kem_ct[0]) + len(kem_ct[1])) / 1024,
        "UOV Signature": sig.astype(np.uint8).nbytes / 1024,
    }

    payload_sizes = [64, 256, 1024, 4096, 16384, 65536]
    enc_throughputs = []
    dec_throughputs = []

    for sz in payload_sizes:
        msg = "A" * sz
        iters = max(3, 65536 // sz)

        t0 = time.perf_counter()
        for _ in range(iters):
            pkt = encrypt_message(k_alice, msg, "BENCH")
        dt_enc = (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            decrypt_message(k_bob, pkt)
        dt_dec = (time.perf_counter() - t0) / iters

        enc_throughputs.append((sz / 1024) / dt_enc)
        dec_throughputs.append((sz / 1024) / dt_dec)

    print("=== HANDSHAKE LATENCY (ms) ===")
    for k, v in latencies.items():
        print(f"{k:15s}: {v:8.2f} ms")
    print(f"{'Online Total':15s}: {t_kem_enc + t_uov_sign + t_uov_ver + t_kem_dec:8.2f} ms\n")

    print("=== ARTIFACT SIZES (KB) ===")
    for k, v in sizes_kb.items():
        print(f"{k:15s}: {v:8.2f} KB ({int(v * 1024)} B)")
    print()

    print("=== SPONGE AEAD THROUGHPUT (KB/s) ===")
    for sz, e_tp, d_tp in zip(payload_sizes, enc_throughputs, dec_throughputs):
        print(f"{sz:6d} B -> Encrypt: {e_tp:7.1f} KB/s | Decrypt: {d_tp:7.1f} KB/s")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#4c6ef5", "#4c6ef5", "#15aabf", "#15aabf", "#15aabf", "#15aabf"]
    bars1 = ax1.barh(list(latencies.keys())[::-1], list(latencies.values())[::-1], color=colors[::-1])
    ax1.set_xscale("log")
    ax1.set_title("PQC Handshake Latency Breakdown (Log Scale)")
    ax1.set_xlabel("Time (ms)")
    ax1.grid(True, axis="x", which="both", alpha=0.3)
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w * 1.15, bar.get_y() + bar.get_height() / 2, f"{w:.1f} ms", va="center", fontsize=9)
    ax1.set_xlim(right=max(latencies.values()) * 4)

    bars2 = ax2.barh(list(sizes_kb.keys())[::-1], list(sizes_kb.values())[::-1], color="#2b8a3e")
    ax2.set_xscale("log")
    ax2.set_title("Cryptographic Key & Artifact Sizes (Log Scale)")
    ax2.set_xlabel("Size (KB)")
    ax2.grid(True, axis="x", which="both", alpha=0.3)
    for bar in bars2:
        w = bar.get_width()
        ax2.text(w * 1.15, bar.get_y() + bar.get_height() / 2, f"{w:.2f} KB", va="center", fontsize=9)
    ax2.set_xlim(right=max(sizes_kb.values()) * 4)

    plt.tight_layout()
    plt.savefig("benchmark_latency_sizes.png", dpi=300)

    plt.figure(figsize=(8, 4.5))
    labels = [f"{s}B" if s < 1024 else f"{s // 1024}KB" for s in payload_sizes]
    x = np.arange(len(labels))
    width = 0.36

    plt.bar(x - width / 2, enc_throughputs, width, label="Encrypt + Tag", color="#1864ab")
    plt.bar(x + width / 2, dec_throughputs, width, label="Decrypt + Verify", color="#2b8a3e")
    plt.title("N=48 Dense Cubic Sponge AEAD Throughput")
    plt.xlabel("Message Payload Size")
    plt.ylabel("Throughput (KB/s)")
    plt.xticks(x, labels)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("benchmark_throughput.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    run_benchmarks()
