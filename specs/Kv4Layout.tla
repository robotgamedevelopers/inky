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

\* `k_attn_grp_dec` cooperative 32-row tile (`32 * 33 = 1056` `ushort`s) and
\* `BArena` `/66` scratch alignment (`2112` floats = `8448` bytes = `lcm(256, 66)`).
TileRows           == 32
TileUshortsPerRow  == 33
TileUshorts        == TileRows * TileUshortsPerRow
ScratchAlignFloats == 2112

PosSeq      == <<0, 1, 31, 32, 63>>
NPos        == Len(PosSeq)
NCoords     == Cap * Passes * 2 * Heads * NPos

HeadBytes    == B * RowBytes
PlaneBytes   == Heads * HeadBytes
PassBytes    == 2 * PlaneBytes
BlockStride  == Passes * PassBytes
DcTableBytes == Passes * Heads * DcRowBytes

At(s, p, k, h, pi) ==
  (((s * Passes + p) * 2 + k) * Heads + h) * NPos + (pi - 1)

VARIABLES s, p, k, h, pi, nib_addr, sc_addr, dc_addr, prev_end, seen, dc_seen
vars == <<s, p, k, h, pi, nib_addr, sc_addr, dc_addr, prev_end, seen, dc_seen>>

Init ==
  /\ s = 0 /\ p = 0 /\ k = 0 /\ h = 0 /\ pi = 1
  /\ nib_addr = 0
  /\ sc_addr = NibbleBytes
  /\ dc_addr = 0
  /\ prev_end = 0
  /\ seen = << <<0, NibbleBytes + ScaleBytes>> >>
  /\ dc_seen = << <<0, DcRowBytes>> >>

\* Advance coordinates via odometer carry (independent of `At` / `Ordered` inverse division)
\* and compute byte offsets using Metal's `KV_PASS_BYTES` / `KV_PLANE_BYTES` / `KV_HEAD_BYTES`
\* additive axis strides.
Next ==
  \/ /\ At(s, p, k, h, pi) < NCoords - 1
     /\ LET c_pi == pi = NPos
            ppi  == IF c_pi THEN 1 ELSE pi + 1
            c_h  == c_pi /\ (h = Heads - 1)
            hh   == IF ~c_pi THEN h ELSE IF c_h THEN 0 ELSE h + 1
            c_k  == c_h /\ (k = 1)
            kk   == IF ~c_h THEN k ELSE IF c_k THEN 0 ELSE k + 1
            c_p  == c_k /\ (p = Passes - 1)
            pp   == IF ~c_k THEN p ELSE IF c_p THEN 0 ELSE p + 1
            ss   == IF c_p THEN s + 1 ELSE s
            pos  == PosSeq[ppi]
            step_bytes  == IF Bug = "stride64" THEN NibbleBytes ELSE RowBytes
            slot_stride == IF Bug = "nosc"
                           THEN Passes * 2 * Heads * B * NibbleBytes
                           ELSE BlockStride
            na   == ss * slot_stride
                    + pp * PassBytes
                    + kk * PlaneBytes
                    + hh * HeadBytes
                    + pos * step_bytes
            sa   == na + NibbleBytes
            da   == IF Bug = "dcslot" THEN hh * DcRowBytes ELSE (pp * Heads + hh) * DcRowBytes
        IN /\ s' = ss /\ p' = pp /\ k' = kk /\ h' = hh /\ pi' = ppi
           /\ prev_end' = sc_addr + ScaleBytes
           /\ nib_addr' = na
           /\ sc_addr'  = sa
           /\ dc_addr'  = da
           /\ seen'     = Append(seen, <<na, sa + ScaleBytes>>)
           /\ dc_seen'  = IF ss = 0 /\ kk = 0 /\ ppi = 1
                          THEN Append(dc_seen, <<da, da + DcRowBytes>>)
                          ELSE dc_seen
  \/ /\ At(s, p, k, h, pi) = NCoords - 1
     /\ UNCHANGED vars

\* Non-circular `Ordered` invariant: checks strictly monotonic step progression (`prev_end <= nib_addr`)
\* and recovers every coordinate `(s, p, k, h, PosSeq[pi])` from `nib_addr` / `dc_addr` via integer
\* division & modulo (`\div`, `%`), plus verifies `32x33` `ushort` tile copy & `/66` scratch alignment.
TileAndScratchAligned ==
  /\ TileUshorts * 2 = TileRows * RowBytes
  /\ (RowBytes % 2) = 0
  /\ (TileUshortsPerRow - 1) * 2 = NibbleBytes
  /\ (ScratchAlignFloats % 64) = 0
  /\ ((ScratchAlignFloats * 4) % RowBytes) = 0
  /\ \A m \in 0..Cap : (((m * ScratchAlignFloats) * 4) % RowBytes) = 0

Ordered ==
  LET row_idx  == nib_addr \div RowBytes
      head_idx == row_idx \div B
      pk_idx   == head_idx \div Heads
      sp_idx   == pk_idx \div 2
      dc_idx   == dc_addr \div DcRowBytes
  IN /\ prev_end <= nib_addr
     /\ (nib_addr % RowBytes) = 0
     /\ (row_idx % B) = PosSeq[pi]
     /\ (head_idx % Heads) = h
     /\ (pk_idx % 2) = k
     /\ (sp_idx % Passes) = p
     /\ (sp_idx \div Passes) = s
     /\ sc_addr - nib_addr = NibbleBytes
     /\ (sc_addr % 2) = 0
     /\ (dc_addr % DcRowBytes) = 0
     /\ (dc_idx % Heads) = h
     /\ (dc_idx \div Heads) = p
     /\ TileAndScratchAligned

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
