# Neural self-rewiring sponge v3.1 — implementation specification

Status: experimental research construction; **not approved cryptography**.

This document specifies the behavior implemented by `pqc_neural/sponge_v3.py`.
Integers are unsigned and bit 0 is the least-significant bit. Byte strings
represent integers in little-endian order for the permutation interface.

## State layout

- Neuron register: 128 bits, bits 0..127.
- Topology register: 512 addresses × 7 bits = 3,584 bits.
- Total permutation state: 3,712 bits = 464 bytes.
- Address index for target `t`, slot `s`: `4*t+s`.
- Address extraction: `(topology >> (7*(4*t+s))) & 0x7f`.
- Four slots are assigned to each target; six unordered slot pairs are processed
  in this exact order: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3).

## One neuron layer

Targets are processed in ascending order 0..127. For each target, process the
six slot pairs in the order above. Let `a` and `b` be the selected source
addresses. If either source equals the target, skip the gate. Otherwise update
the target bit in place:

`n[t] := n[t] XOR (n[a] AND n[b])`.

The topology is held constant during the complete neuron layer. Duplicate
source addresses are permitted; if a=b, the operation reduces to a controlled
NOT when that source bit is 1.

The inverse layer applies the exact same gates in reverse target order and
reverse pair order. Each permitted gate is an involution because neither
control is the target.

## Rewiring function

The topology is split into two 1,792-bit halves L and R. There are 12 Feistel
rounds. For round r=0..11:

`(L,R) := (R, L XOR F(R,n,r))`.

All values are masked to 1,792 bits. The neuron tweak is the 128-bit neuron
register repeated 14 times to form 1,792 bits.

For a 1,792-bit value x, `ROTL(x,k)` is rotation modulo 1,792 bits.
Define:

- a = ROTL(R, 17+11r)
- b = ROTL(R, 43+7r)
- c = ROTL(R, 91+13r)
- d = ROTL(R, 137+17r)
- q = (b AND c) XOR (a AND d) XOR (c AND d)
- k = ROTL(repeated_neuron_tweak, 19+23r)
- C = RC(r) OR (RC(r+29) shifted left 128)

Then `F(R,n,r) = (a XOR d XOR q XOR k XOR C) mod 2^1792`.

Define arithmetic modulo `2^64`. Let
`x = 0x9E3779B97F4A7C15 * (i+1)` and
`y = 0xD1B54A32D192ED03 * (i+3)`. Then, in order:

- `x := x XOR (x >> 30)`
- `x := x * 0xBF58476D1CE4E5B9`
- `x := x XOR (x >> 27)`
- `y := y XOR (y >> 31)`
- `y := y * 0x94D049BB133111EB`
- `y := y XOR (y >> 29)`

After each multiplication, reduce modulo `2^64`. Finally,
`RC(i) = x OR (y << 64)`, a 128-bit value.

## Full permutation

There are 24 outer rounds. In round r:

1. XOR the low 128 bits of RC(r) into the neuron register.
2. Apply one neuron layer using the current topology.
3. Rewire the topology using the updated neuron register as the tweak.

The output state is the neuron register concatenated above the topology
register (neuron bits occupy the least-significant 128 bits).

## Sponge interface

The input frame is:

`"PQCN-SELF-REWIRING-SPONGE-V3.1\0" || byte(domain_length) || domain || uint64_be(message_length) || message`.

Domain must be 1..255 bytes. The message is bytes. The framed input is padded
by appending 0x01, then zero bytes until the length is a multiple of 32 bytes,
then setting the high bit of the final byte (OR with 0x80). Each 32-byte block
is XORed into the low 256 state bits (little-endian) and followed by the
permutation. Output is the low 32 state bytes, permuting between output blocks.
The XOF accepts output lengths from 0 through 1 MiB.

## Verification obligations

The independent reference implementation is in `tests/reference_sponge_v3.py`.
Tests must compare complete permutation outputs, not merely inverse round trips.
A successful round-trip alone cannot detect two mutually consistent mistakes.
