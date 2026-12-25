import json
import socket
import struct
import numpy as np
from pqc_neural import (
    decrypt_message,
    encrypt_message,
    fo_kem_decapsulate,
    fo_kem_keygen,
    uov_keygen,
    uov_verify,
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
    alice_pk = np.frombuffer(recv_msg(conn := socket.socket(socket.AF_INET, socket.SOCK_STREAM)), dtype=np.int64) if False else None
    bob_kem_pk, bob_kem_sk = fo_kem_keygen()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((HOST, PORT))
        srv.listen(1)
        print(f"Bob listening on {HOST}:{PORT}")

        conn, addr = srv.accept()
        with conn:
            print(f"Connected: {addr}")

            alice_sig_pk = np.frombuffer(recv_msg(conn), dtype=np.int64).reshape(44, 108, 108)

            seed_a, t_bytes = bob_kem_pk
            send_msg(conn, struct.pack("!I", len(seed_a)) + seed_a + t_bytes)

            u_len = struct.unpack("!I", recv_msg(conn))[0]
            ct_blob = recv_msg(conn)
            kem_ct = (ct_blob[:u_len], ct_blob[u_len:])
            sig = np.frombuffer(recv_msg(conn), dtype=np.int64)

            assert uov_verify(alice_sig_pk, kem_ct[0] + kem_ct[1], sig)
            session_key = fo_kem_decapsulate(bob_kem_sk, kem_ct)
            print(f"Session key: {session_key.hex()[:24]}...")

            while True:
                raw = recv_msg(conn)
                if raw is None:
                    break
                pkt = json.loads(raw.decode("utf-8"))
                msg = decrypt_message(session_key, pkt)
                print(f"Alice: {msg}")

                reply = input("Bob> ")
                if reply == "/quit":
                    break
                out_pkt = encrypt_message(session_key, reply, "Bob->Alice")
                send_msg(conn, json.dumps(out_pkt).encode("utf-8"))

if __name__ == "__main__":
    main()
