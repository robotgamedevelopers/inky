---------------------------- MODULE Kv4LayoutTrace --------------------------
\* Runtime trace conformance spec binding `src/blocks.rs` (`KvMode::Kv4`
\* `BlockPool::offset`, `metal_in_slot_byte_offset_mode`, `kv4_key_row_at`, and
\* `kv4_dc_mean_offset`) at production `Full` (8 passes, 540,672 B/slot),
\* `Window` (40 passes, 2,703,360 B/slot), and `PB` `K_DC_ROT` (48 passes,
\* 98,304 B) geometry.
EXTENDS Integers, Sequences, Kv4LayoutTraceData

ProdCap        == 4
ProdHeads      == 8
ProdB          == 64
ProdHD         == 128
NibbleBytes    == 64
ScaleBytes     == 2
RowBytes       == 66
ProdFullPasses == 8
ProdWinPasses  == 40
ProdTotalSlots == 48

FullStride   == ProdFullPasses * 2 * ProdHeads * ProdB * RowBytes
WinStride    == ProdWinPasses  * 2 * ProdHeads * ProdB * RowBytes
DcRowBytes   == ProdHD * 2
DcTableBytes == ProdTotalSlots * ProdHeads * DcRowBytes

ProdRowNib(stride, s, p, k, h, pos) ==
  s * stride + (((p * 2 + k) * ProdHeads + h) * ProdB + pos) * RowBytes

ProdDcOff(sp, h) ==
  (sp * ProdHeads + h) * DcRowBytes

FullLen  == Len(Kv4FullTrace)
WinLen   == Len(Kv4WinTrace)
DcLen    == Len(Kv4DcTrace)
TotalLen == FullLen + WinLen + DcLen

EntryAt(idx) ==
  IF idx <= FullLen
  THEN <<"full", Kv4FullTrace[idx]>>
  ELSE IF idx <= FullLen + WinLen
       THEN <<"window", Kv4WinTrace[idx - FullLen]>>
       ELSE <<"dc", Kv4DcTrace[idx - FullLen - WinLen]>>

VARIABLES n, mode, s, p, k, h, pos, nib_addr, sc_addr, prev_mode, prev_end
vars == <<n, mode, s, p, k, h, pos, nib_addr, sc_addr, prev_mode, prev_end>>

UnpackInit ==
  LET cur == EntryAt(1)
      row == cur[2]
  IN /\ mode = cur[1]
     /\ s = row[1] /\ p = row[2] /\ k = row[3] /\ h = row[4] /\ pos = row[5]
     /\ nib_addr = row[6] /\ sc_addr = row[7]
     /\ prev_mode = "init" /\ prev_end = 0

Init ==
  /\ n = 1
  /\ UnpackInit

Next ==
  \/ /\ n < TotalLen
     /\ n' = n + 1
     /\ prev_mode' = mode
     /\ prev_end'  = IF mode = "dc" THEN nib_addr + DcRowBytes ELSE sc_addr + ScaleBytes
     /\ LET cur == EntryAt(n')
            row == cur[2]
        IN /\ mode' = cur[1]
           /\ IF cur[1] = "dc"
              THEN /\ s' = 0 /\ p' = row[1] /\ k' = 0 /\ h' = row[2] /\ pos' = 0
                   /\ nib_addr' = row[3] /\ sc_addr' = row[3]
              ELSE /\ s' = row[1] /\ p' = row[2] /\ k' = row[3] /\ h' = row[4] /\ pos' = row[5]
                   /\ nib_addr' = row[6] /\ sc_addr' = row[7]
  \/ /\ n = TotalLen
     /\ UNCHANGED vars

Ordered ==
  IF mode = "full"
  THEN /\ FullStride = 540672
       /\ nib_addr = ProdRowNib(FullStride, s, p, k, h, pos)
       /\ sc_addr  = nib_addr + NibbleBytes
       /\ (sc_addr % 2) = 0
  ELSE IF mode = "window"
       THEN /\ WinStride = 2703360
            /\ nib_addr = ProdRowNib(WinStride, s, p, k, h, pos)
            /\ sc_addr  = nib_addr + NibbleBytes
            /\ (sc_addr % 2) = 0
       ELSE /\ DcTableBytes = 98304
            /\ nib_addr = ProdDcOff(p, h)
            /\ (nib_addr % 2) = 0

Inside ==
  IF mode = "full"
  THEN /\ s \in 0..(ProdCap - 1) /\ p \in 0..(ProdFullPasses - 1)
       /\ s * FullStride <= nib_addr
       /\ sc_addr + ScaleBytes <= (s + 1) * FullStride
  ELSE IF mode = "window"
       THEN /\ s \in 0..(ProdCap - 1) /\ p \in 0..(ProdWinPasses - 1)
            /\ s * WinStride <= nib_addr
            /\ sc_addr + ScaleBytes <= (s + 1) * WinStride
       ELSE /\ p \in 0..(ProdTotalSlots - 1) /\ h \in 0..(ProdHeads - 1)
            /\ 0 <= nib_addr
            /\ nib_addr + DcRowBytes <= DcTableBytes

NoCollision ==
  prev_mode = mode => prev_end <= nib_addr

Spec == Init /\ [][Next]_vars
=============================================================================
