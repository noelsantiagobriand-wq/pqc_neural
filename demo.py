import time
from pqc_neural import (
    fo_kem_keygen, fo_kem_encapsulate, fo_kem_decapsulate,
    uov_keygen, uov_sign, uov_verify,
    encrypt_message, decrypt_message
)

if __name__ == "__main__":
    t0 = time.perf_counter()
    alice_pk, alice_sk = uov_keygen()
    bob_pk, bob_sk = fo_kem_keygen()

    kem_ct, k_alice = fo_kem_encapsulate(bob_pk)
    sig = uov_sign(alice_sk, kem_ct[0] + kem_ct[1])

    assert uov_verify(alice_pk, kem_ct[0] + kem_ct[1], sig)
    k_bob = fo_kem_decapsulate(bob_sk, kem_ct)
    assert k_alice == k_bob

    pkt = encrypt_message(k_alice, "Mutually authenticated 128-bit PQC session!", "A->B")
    msg = decrypt_message(k_bob, pkt)
    dt = (time.perf_counter() - t0) * 1000

    print(f"Time: {dt:.1f} ms | Key: {k_alice.hex()[:24]}... | Msg: {msg}")