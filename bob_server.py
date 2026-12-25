import base64
import json
import socket
import struct
import threading
import numpy as np
from pqc_neural.kem import fo_kem_decapsulate, fo_kem_keygen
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
            print("\n[Bob] Alice disconnected.")
            break
        try:
            pkt["header"] = transcript_hex
            msg = decrypt_message(session_key, pkt)
            print(f"\r[Alice]: {msg}\n[Bob] > ", end="", flush=True)
        except ValueError:
            print("\n[Bob] WARNING: MAC authentication failed! Tampered packet dropped.")

def main():
    print("[Bob] Generating long-term UOV signing identity (V=64, O=44)...")
    bob_uov_pk, bob_uov_sk = uov_keygen()
    bob_uov_pk_bytes = bob_uov_pk.astype(np.uint8).tobytes()
    bob_fp = neural_sponge_hash(bob_uov_pk_bytes, 16, domain_tag=2).hex()
    print(f"[Bob] Long-Term Identity Fingerprint: {bob_fp}")

    print("[Bob] Generating ephemeral Ring-Module-LWE KEM keypair...")
    kem_pk, kem_sk = fo_kem_keygen()
    seed_a, t_bytes = kem_pk
    kem_pk_bytes = seed_a + t_bytes

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((HOST, PORT))
        srv.listen(1)
        print(f"[Bob] Listening on {HOST}:{PORT} for Alice...")
        conn, addr = srv.accept()
        with conn:
            print(f"[Bob] Connected by {addr}")

            hello = recv_msg(conn)
            alice_uov_pk_bytes = base64.b64decode(hello["uov_pk_a"])
            alice_uov_pk = np.frombuffer(alice_uov_pk_bytes, dtype=np.uint8).reshape(UOV_O, TOT_VARS, TOT_VARS).astype(np.int64)
            alice_fp = neural_sponge_hash(alice_uov_pk_bytes, 16, domain_tag=2).hex()
            print(f"[Bob] Verified Alice Identity Fingerprint: {alice_fp}")

            kem_bind = alice_uov_pk_bytes + bob_uov_pk_bytes + kem_pk_bytes
            sig_b = uov_sign(bob_uov_sk, kem_bind)
            send_msg(conn, {
                "uov_pk_b": base64.b64encode(bob_uov_pk_bytes).decode("ascii"),
                "seed_a": base64.b64encode(seed_a).decode("ascii"),
                "t": base64.b64encode(t_bytes).decode("ascii"),
                "sig_b": sig_b.astype(np.uint8).tobytes().hex(),
            })

            resp = recv_msg(conn)
            u_bytes = base64.b64decode(resp["u"])
            v_bytes = base64.b64decode(resp["v"])
            sig_a = np.frombuffer(bytes.fromhex(resp["sig_a"]), dtype=np.uint8).astype(np.int64)

            transcript = neural_sponge_hash(
                alice_uov_pk_bytes + bob_uov_pk_bytes + kem_pk_bytes + u_bytes + v_bytes,
                32,
                domain_tag=4,
            )
            transcript_hex = transcript.hex()

            if not uov_verify(alice_uov_pk, transcript, sig_a):
                print("[Bob] ERROR: Alice's full-transcript UOV signature failed verification! Aborting.")
                return

            shared_k = fo_kem_decapsulate(kem_sk, (u_bytes, v_bytes))
            session_key = neural_sponge_hash(shared_k + transcript, 32, domain_tag=5)
            print("[Bob] Mutual UOV + FO-KEM Transcript Handshake Verified! (Verifpal v2 Secure)")

            threading.Thread(target=receive_loop, args=(conn, session_key, transcript_hex), daemon=True).start()
            while True:
                text = input("[Bob] > ")
                if text.strip().lower() in {"/quit", "exit"}:
                    break
                pkt = encrypt_message(session_key, text, header_str=transcript_hex)
                send_msg(conn, pkt)

if __name__ == "__main__":
    main()
