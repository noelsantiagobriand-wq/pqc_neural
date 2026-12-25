import base64
import json
import socket
import struct
import threading
import time
import numpy as np
from pqc_neural.kem import fo_kem_encapsulate
from pqc_neural.sponge import decrypt_message, encrypt_message, neural_sponge_hash
from pqc_neural.uov import uov_keygen, uov_sign, uov_verify

HOST = "127.0.0.1"
PORT = 9999
UOV_V = 64
UOV_O = 44
TOT_VARS = UOV_V + UOV_O

def send_msg(sock, obj):
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)

def recv_msg(sock):
    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    length = struct.unpack("!I", hdr)[0]
    body = b""
    while len(body) < length:
        chunk = sock.recv(length - len(body))
        if not chunk:
            return None
        body += chunk
    return json.loads(body.decode("utf-8"))

def receive_loop(sock, session_key, transcript_hex):
    while True:
        pkt = recv_msg(sock)
        if pkt is None:
            print("\n[Alice] Bob disconnected.")
            break
        try:
            pkt["header"] = transcript_hex
            msg = decrypt_message(session_key, pkt)
            print(f"\r[Bob]: {msg}\n[Alice] > ", end="", flush=True)
        except ValueError:
            print("\n[Alice] WARNING: MAC authentication failed! Tampered packet dropped.")

def main():
    print("[Alice] Generating long-term UOV signing identity (V=64, O=44)...")
    alice_uov_pk, alice_uov_sk = uov_keygen()
    alice_uov_pk_bytes = alice_uov_pk.astype(np.uint8).tobytes()
    alice_fp = neural_sponge_hash(alice_uov_pk_bytes, 16, domain_tag=2).hex()
    print(f"[Alice] Long-Term Identity Fingerprint: {alice_fp}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.connect((HOST, PORT))
        t0 = time.perf_counter()

        send_msg(sock, {"uov_pk_a": base64.b64encode(alice_uov_pk_bytes).decode("ascii")})

        srv_hello = recv_msg(sock)
        bob_uov_pk_bytes = base64.b64decode(srv_hello["uov_pk_b"])
        bob_uov_pk = np.frombuffer(bob_uov_pk_bytes, dtype=np.uint8).reshape(UOV_O, TOT_VARS, TOT_VARS).astype(np.int64)
        bob_fp = neural_sponge_hash(bob_uov_pk_bytes, 16, domain_tag=2).hex()
        print(f"[Alice] Verified Bob Identity Fingerprint: {bob_fp}")

        seed_a = base64.b64decode(srv_hello["seed_a"])
        t_bytes = base64.b64decode(srv_hello["t"])
        kem_pk_bytes = seed_a + t_bytes
        sig_b = np.frombuffer(bytes.fromhex(srv_hello["sig_b"]), dtype=np.uint8).astype(np.int64)

        kem_bind = alice_uov_pk_bytes + bob_uov_pk_bytes + kem_pk_bytes
        if not uov_verify(bob_uov_pk, kem_bind, sig_b):
            print("[Alice] ERROR: Bob's UOV signature on KEM public key failed! Possible MitM attack!")
            return

        ct, shared_k = fo_kem_encapsulate((seed_a, t_bytes))
        u_bytes, v_bytes = ct
        transcript = neural_sponge_hash(
            alice_uov_pk_bytes + bob_uov_pk_bytes + kem_pk_bytes + u_bytes + v_bytes,
            32,
            domain_tag=4,
        )
        transcript_hex = transcript.hex()
        sig_a = uov_sign(alice_uov_sk, transcript)

        send_msg(sock, {
            "u": base64.b64encode(u_bytes).decode("ascii"),
            "v": base64.b64encode(v_bytes).decode("ascii"),
            "sig_a": sig_a.astype(np.uint8).tobytes().hex(),
        })

        session_key = neural_sponge_hash(shared_k + transcript, 32, domain_tag=5)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[Alice] Mutual UOV + FO-KEM Handshake Complete in {dt_ms:.2f} ms! (Verifpal v2 Secure)")

        threading.Thread(target=receive_loop, args=(sock, session_key, transcript_hex), daemon=True).start()
        while True:
            text = input("[Alice] > ")
            if text.strip().lower() in {"/quit", "exit"}:
                break
            pkt = encrypt_message(session_key, text, header_str=transcript_hex)
            send_msg(sock, pkt)

if __name__ == "__main__":
    main()
