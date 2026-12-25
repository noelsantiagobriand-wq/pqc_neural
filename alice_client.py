import json
import socket
import struct
import numpy as np
from pqc_neural import (
    decrypt_message,
    encrypt_message,
    fo_kem_encapsulate,
    uov_keygen,
    uov_sign,
)

HOST = "127.0.0.1"
PORT = 5000

def send_msg(conn, payload_bytes):
    conn.sendall(struct.pack("!I", len(payload_bytes)) + payload_bytes)

def recv_msg(conn):
    raw_len = conn.recv(4)
    if not raw_len:
        return None
    length = struct.unpack("!I", raw_len)[0]
    buf = bytearray()
    while len(buf) < length:
        chunk = conn.recv(length - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def main():
    alice_sig_pk, alice_sig_sk = uov_keygen()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as conn:
        conn.connect((HOST, PORT))

        send_msg(conn, alice_sig_pk.astype(np.int64).tobytes())

        pk_blob = recv_msg(conn)
        seed_len = struct.unpack("!I", pk_blob[:4])[0]
        seed_a = pk_blob[4:4 + seed_len]
        t_bytes = pk_blob[4 + seed_len:]
        bob_kem_pk = (seed_a, t_bytes)

        kem_ct, session_key = fo_kem_encapsulate(bob_kem_pk)
        sig = uov_sign(alice_sig_sk, kem_ct[0] + kem_ct[1])

        send_msg(conn, struct.pack("!I", len(kem_ct[0])))
        send_msg(conn, kem_ct[0] + kem_ct[1])
        send_msg(conn, sig.astype(np.int64).tobytes())
        print(f"Session key: {session_key.hex()[:24]}...")

        while True:
            text = input("Alice> ")
            if text == "/quit":
                break
            pkt = encrypt_message(session_key, text, "Alice->Bob")
            send_msg(conn, json.dumps(pkt).encode("utf-8"))

            raw = recv_msg(conn)
            if raw is None:
                break
            reply_pkt = json.loads(raw.decode("utf-8"))
            print(f"Bob: {decrypt_message(session_key, reply_pkt)}")

if __name__ == "__main__":
    main()