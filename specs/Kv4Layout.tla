------------------------------ MODULE Kv4Layout -----------------------------
\* Self-contained `--kv4` (`WHT-KV4`) 64-token block pool and PB DC-mean layout.
\* Each 128-dim K or V row packs 64 nibble bytes (`qs[64]`) followed immediately
\* by a 2-byte fp16 RMS scale (`sc`), giving RowBytes = 66 bytes per token-head.
\* Key rotated DC-means (`K_DC_ROT`) live in PB at `[pass][head][128]` fp16
\* (256 bytes per `(pass, head)`), folded into the attention sink `-<qp, mu_rot>`.
\*
\* Mutants:
\*   Bug = "stride64" steps rows by 64 instead of 66 -> scale overlaps next row (`NoCollision`).
\*   Bug = "nosc"     sizes slot stride by 64B rows  -> slot 1 crosses into slot 0 (`Inside`).
\*   Bug = "dcslot"   drops pass from K_DC_ROT index -> pass 1 DC-mean collides (`NoCollision`).
EXTENDS Integers, Sequences

CONSTANTS Cap, Bug
ASSUME Cap \in {3, 4} /\ Bug \in {"none", "stride64", "nosc", "dcslot"}

Passes      == 2
Heads       == 2
B           == 64
NibbleBytes == 64
ScaleBytes  == 2
RowBytes    == NibbleBytes + ScaleBytes
DcRowBytes  == 256

PosSeq      == <<0, 1, 31, 32, 63>>
NPos        == Len(PosSeq)
NCoords     == Cap * Passes * 2 * Heads * NPos

BlockStride  == Passes * 2 * Heads * B * RowBytes
DcTableBytes == Passes * Heads * DcRowBytes

\* Specification formulas (not called by Next).
FormulaNib(s, p, k, h, pos) ==
  s * BlockStride + (((p * 2 + k) * Heads + h) * B + pos) * RowBytes

FormulaSc(s, p, k, h, pos) ==
  FormulaNib(s, p, k, h, pos) + NibbleBytes

FormulaDc(p, h) ==
  (p * Heads + h) * DcRowBytes

At(s, p, k, h, pi) ==
  (((s * Passes + p) * 2 + k) * Heads + h) * NPos + (pi - 1)

VARIABLES s, p, k, h, pi, nib_addr, sc_addr, dc_addr, seen, dc_seen
vars == <<s, p, k, h, pi, nib_addr, sc_addr, dc_addr, seen, dc_seen>>

Init ==
  /\ s = 0 /\ p = 0 /\ k = 0 /\ h = 0 /\ pi = 1
  /\ nib_addr = 0
  /\ sc_addr = NibbleBytes
  /\ dc_addr = 0
  /\ seen = << <<0, NibbleBytes + ScaleBytes>> >>
  /\ dc_seen = << <<0, DcRowBytes>> >>

Next ==
  \/ /\ At(s, p, k, h, pi) < NCoords - 1
     /\ LET n    == At(s, p, k, h, pi) + 1
            q1   == n \div NPos
            ppi  == (n - q1 * NPos) + 1
            q2   == q1 \div Heads
            hh   == q1 - q2 * Heads
            q3   == q2 \div 2
            kk   == q2 - q3 * 2
            ss   == q3 \div Passes
            pp   == q3 - ss * Passes
            pos  == PosSeq[ppi]
            step_bytes  == IF Bug = "stride64" THEN NibbleBytes ELSE NibbleBytes + ScaleBytes
            slot_stride == IF Bug = "nosc"
                           THEN Passes * 2 * Heads * B * NibbleBytes
                           ELSE Passes * 2 * Heads * B * (NibbleBytes + ScaleBytes)
            na   == ss * slot_stride + (((pp * 2 + kk) * Heads + hh) * B + pos) * step_bytes
            sa   == na + NibbleBytes
            da   == IF Bug = "dcslot" THEN hh * DcRowBytes ELSE (pp * Heads + hh) * DcRowBytes
        IN /\ s' = ss /\ p' = pp /\ k' = kk /\ h' = hh /\ pi' = ppi
           /\ nib_addr' = na
           /\ sc_addr'  = sa
           /\ dc_addr'  = da
           /\ seen'     = Append(seen, <<na, sa + ScaleBytes>>)
           /\ dc_seen'  = IF ss = 0 /\ kk = 0 /\ ppi = 1
                          THEN Append(dc_seen, <<da, da + DcRowBytes>>)
                          ELSE dc_seen
  \/ /\ At(s, p, k, h, pi) = NCoords - 1
     /\ UNCHANGED vars

Ordered ==
  /\ nib_addr = FormulaNib(s, p, k, h, PosSeq[pi])
  /\ sc_addr  = FormulaSc(s, p, k, h, PosSeq[pi])
  /\ (sc_addr % 2) = 0
  /\ dc_addr  = FormulaDc(p, h)

Inside ==
  /\ nib_addr + NibbleBytes = sc_addr
  /\ s * BlockStride <= nib_addr
  /\ sc_addr + ScaleBytes <= (s + 1) * BlockStride
  /\ (s + 1) * BlockStride <= Cap * BlockStride
  /\ 0 <= dc_addr
  /\ dc_addr + DcRowBytes <= DcTableBytes

Disjoint(r1, r2) == r1[2] <= r2[1] \/ r2[2] <= r1[1]

NoCollision ==
  /\ \A x, y \in 1..Len(seen) : x # y => Disjoint(seen[x], seen[y])
  /\ \A x, y \in 1..Len(dc_seen) : x # y => Disjoint(dc_seen[x], dc_seen[y])

Spec == Init /\ [][Next]_vars
=============================================================================
