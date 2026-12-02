------------------------------ MODULE ThinkCap ------------------------------
\* Formal specification of Inkling serve's multi-message thinking-token cap and
\* output-position answer-room state machine (`src/serve/think_cap.rs`,
\* `ThinkBudget` + speculative verify loop + `TurnDelivery` reconciliation in
\* `src/serve.rs`, and `ToolCallGrammar` `Idle -> Header -> Json` transitions
\* in `src/json_grammar.rs`).
\*
\* Models PR #241 (`rowan/fast-thinking-reentry`) semantics across arbitrary
\* multi-message turns:
\* 1. Output-position `Room`: `close_len = bridge_len + 2`,
\*    `room = Min(answer_room, max_gen \div 2)`,
\*    `close_from = Max(0, max_gen - (close_len + room))`,
\*    `first_message_limit = Max(0, close_from - THINK_OPEN)`.
\*    When `first_message_limit = 0`, `Budget::NoThinking` latches `hard_banned`
\*    before token 0. Otherwise `eff_budget = Min(req_budget, first_message_limit)`
\*    and `room_clamped = (first_message_limit < req_budget)`.
\* 2. Dynamic `think_banned`: `<|content_thinking|>` is masked out after a cap
\*    hit (`hard_banned`), once `used >= eff_budget`, or whenever opening at
\*    output index `seen` could not think one token before `close_from`
\*    (`~MayOpenAt(close_from, seen)`). Whenever `~think_banned`,
\*    `<|content_thinking|>` may open at token 0 or in any `<|message_model|>`
\*    header (at turn start, re-entry after a natural `<|end_message|>`, or
\*    opening thinking after text).
\* 3. Inside an open thinking message (`in_think = TRUE`), `<|content_thinking|>`
\*    counts as continuing thinking AND increments `used` by 1 just like any
\*    other thinking body token (`ThinkCapNestedCThinkFree`), while every
\*    closing token (`End`, `EndSampling`, `RoleStop`, `MsgModel`, `CText`,
\*    `CTool`) closes thinking naturally without firing a cap hit.
\* 4. Speculative verify gate `draft_ok(k)` (`k \in 1..4`):
\*    - when `in_think`: `used + k < eff_budget /\ ~MustCloseAt(close_from, seen + k)`
\*    - when `~in_think`: `think_banned \/ (MayOpenAt(close_from, seen + k) /\ (k < 4 \/ used + (k - 3) < eff_budget))`
\*    preventing both the 5-token `[CThink, body, End, MsgModel, CThink]`
\*    re-entry overflow (Hole A) and the `seen = close_from - 1` pre-close
\*    short-circuit (Hole B) (`ThinkCapDraftBoundaryHole`).
\* 5. `role_stopped` freeze on `ThinkBudget` (`PostRoleStopObserve`), forced
\*    `bridge ++ [<|end_message|>, <|message_model|>]` queue drain into
\*    `ToolCallGrammar` `"Header"` mode, and deferred `think_cap_room_clamped`.

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS Budgets, MaxGens, AnswerRooms, BridgeLens, Bug

ASSUME MaxGens # {} /\ \A mg \in MaxGens : mg >= 1
ASSUME Budgets # {} /\ \A b \in Budgets : b >= 0
ASSUME AnswerRooms # {} /\ \A r \in AnswerRooms : r >= 0
ASSUME BridgeLens # {} /\ \A bl \in BridgeLens : bl >= 0

VARIABLES
  req_budget,
  max_gen,
  answer_room,
  bridge_len,
  eff_budget,
  close_from,
  room_clamped,
  seen,
  gen,
  in_think,
  entered_think,
  role_stopped,
  post_stop_checked,
  used,
  think_span_emitted,
  recorded_thinking,
  hard_banned,
  think_banned,
  draft_ok_vec,
  hit_at,
  cont_at_cap,
  mode,
  forcing,
  grammar_mode,
  header_has_tok,
  json_ready,
  last_committed_close_msg_model,
  post_close_tokens,
  answer_tokens,
  cap_answer_tokens,
  cap_tool_call,
  published_hits,
  published_clamp,
  published_tool,
  published_cap_answer,
  done_reason

vars == <<
  req_budget, max_gen, answer_room, bridge_len, eff_budget, close_from,
  room_clamped, seen, gen, in_think, entered_think, role_stopped,
  post_stop_checked, used, think_span_emitted, recorded_thinking,
  hard_banned, think_banned, draft_ok_vec, hit_at, cont_at_cap, mode,
  forcing, grammar_mode, header_has_tok, json_ready,
  last_committed_close_msg_model, post_close_tokens, answer_tokens,
  cap_answer_tokens, cap_tool_call, published_hits, published_clamp,
  published_tool, published_cap_answer, done_reason
>>

THINK_OPEN == 2
DraftKs == 1..4

Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a >= b THEN a ELSE b
MaxInSet(S) == CHOOSE x \in S : \A y \in S : x >= y

MAX_GEN    == MaxInSet(MaxGens)
MAX_BUDGET == MaxInSet(Budgets)
MAX_BRIDGE == MaxInSet(BridgeLens)
UNBOUNDED_CF == MAX_GEN + 10

CloseLenFor(bl) == bl + 2

CloseSeqFor(bl) ==
  (IF bl = 0 THEN <<>> ELSE [i \in 1..bl |-> "BridgeTok"]) \o <<"End", "MsgModel">>

SpecRoomFor(mg, ar) == Min(ar, mg \div 2)

SpecCloseFromFor(mg, ar, bl) ==
  Max(0, mg - (CloseLenFor(bl) + SpecRoomFor(mg, ar)))

SpecFirstMsgLimitFor(mg, ar, bl) ==
  Max(0, SpecCloseFromFor(mg, ar, bl) - THINK_OPEN)

MustCloseAt(cf, at) == at >= cf

MayOpenAt(cf, at) == ~MustCloseAt(cf, Max(at, THINK_OPEN - 1) + 1)

CloseSeq == CloseSeqFor(bridge_len)
Room     == SpecRoomFor(max_gen, answer_room)
SpecCloseFrom ==
  IF req_budget = 0 \/ SpecFirstMsgLimitFor(max_gen, answer_room, bridge_len) = 0 THEN UNBOUNDED_CF
  ELSE SpecCloseFromFor(max_gen, answer_room, bridge_len)
FirstMsgLimit == SpecFirstMsgLimitFor(max_gen, answer_room, bridge_len)

Tokens == {
  "MsgModel", "CThink", "ThinkBody", "BridgeTok", "CText", "TextBody",
  "HeaderTok", "CTool", "JsonBody", "End", "EndSampling", "RoleStop"
}

StopTokens   == {"EndSampling", "RoleStop"}
CloserTokens == {"RoleStop", "CText", "CTool", "MsgModel", "End", "EndSampling"}
GrammarModes == {"Idle", "Header", "Json"}
DoneReasons  == {"none", "stop", "length"}

ImplRoomFor(mg, ar) ==
  IF Bug = "no_half_cap" THEN ar
  ELSE IF Bug = "third_cap" THEN Min(ar, mg \div 3)
  ELSE SpecRoomFor(mg, ar)

ImplCloseLenFor(bl) ==
  IF Bug = "ignore_bridge_len" THEN 2
  ELSE CloseLenFor(bl)

ImplCloseFromFor(mg, ar, bl) ==
  Max(0, mg - (ImplCloseLenFor(bl) + ImplRoomFor(mg, ar)))

ImplThinkBanned(hb, rb, u, eb, cf, s) ==
  IF Bug = "reentry_hole" THEN hb
  ELSE hb \/ (rb > 0 /\ (u >= eb \/ ~MayOpenAt(cf, s)))

ImplDraftOkAt(forcing_len, rb, it, u, eb, tb, cf, s, k) ==
  /\ forcing_len = 0
  /\ (rb = 0 \/
       IF Bug = "be9dd086_draft_ok" THEN
         /\ (~it \/ u + k < eb)
         /\ (tb \/ MayOpenAt(cf, s + k))
       ELSE IF it THEN
         u + k < eb /\ ~MustCloseAt(cf, s + k) /\ (tb \/ MayOpenAt(cf, s + k))
       ELSE
         tb \/ (u + (k - 1) < eb /\ MayOpenAt(cf, s + k)))

ImplDraftVec(forcing_len, rb, it, u, eb, tb, cf, s) ==
  [k \in DraftKs |-> ImplDraftOkAt(forcing_len, rb, it, u, eb, tb, cf, s, k)]

ComputePolicy(rb, mg, ar, bl) ==
  IF rb = 0 THEN
    [eff |-> 0, cf |-> UNBOUNDED_CF, clamped |-> FALSE, ban_init |-> FALSE]
  ELSE
    LET cf_calc == ImplCloseFromFor(mg, ar, bl)
        cf_eff  == IF Bug = "reentry_hole" THEN UNBOUNDED_CF ELSE cf_calc
        lim     == Max(0, cf_calc - THINK_OPEN) IN
    IF Bug = "tiny_max_gen_hole" THEN
      LET l1 == Max(1, lim) IN
      [eff |-> Min(rb, l1), cf |-> UNBOUNDED_CF, clamped |-> (l1 < rb), ban_init |-> FALSE]
    ELSE IF lim = 0 THEN
      [eff |-> 1, cf |-> UNBOUNDED_CF, clamped |-> FALSE, ban_init |-> TRUE]
    ELSE IF Bug = "clamp_le_boundary" THEN
      [eff |-> Min(rb, lim), cf |-> cf_eff, clamped |-> (lim <= rb), ban_init |-> FALSE]
    ELSE
      [eff |-> Min(rb, lim), cf |-> cf_eff, clamped |-> (lim < rb), ban_init |-> FALSE]

InitFor(rb, mg, ar, bl) ==
  LET pol == ComputePolicy(rb, mg, ar, bl)
      tb0 == ImplThinkBanned(pol.ban_init, rb, 0, pol.eff, pol.cf, 0) IN
  /\ req_budget = rb
  /\ max_gen = mg
  /\ answer_room = ar
  /\ bridge_len = bl
  /\ eff_budget = pol.eff
  /\ close_from = pol.cf
  /\ room_clamped = pol.clamped
  /\ seen = 0
  /\ gen = 0
  /\ in_think = FALSE
  /\ entered_think = FALSE
  /\ role_stopped = FALSE
  /\ post_stop_checked = FALSE
  /\ used = 0
  /\ think_span_emitted = 0
  /\ recorded_thinking = 0
  /\ hard_banned = pol.ban_init
  /\ think_banned = tb0
  /\ draft_ok_vec = ImplDraftVec(0, rb, FALSE, 0, pol.eff, tb0, pol.cf, 0)
  /\ hit_at = -1
  /\ cont_at_cap = FALSE
  /\ mode = 0
  /\ forcing = <<>>
  /\ grammar_mode = "Idle"
  /\ header_has_tok = FALSE
  /\ json_ready = FALSE
  /\ last_committed_close_msg_model = FALSE
  /\ post_close_tokens = 0
  /\ answer_tokens = 0
  /\ cap_answer_tokens = 0
  /\ cap_tool_call = FALSE
  /\ published_hits = 0
  /\ published_clamp = 0
  /\ published_tool = 0
  /\ published_cap_answer = 0
  /\ done_reason = "none"

Init ==
  \E rb \in Budgets, mg \in MaxGens, ar \in AnswerRooms, bl \in BridgeLens :
    InitFor(rb, mg, ar, bl)

LegalRawTokens ==
  IF Len(forcing) > 0 THEN
    {"ThinkBody", "End", "EndSampling", "RoleStop"}
  ELSE IF seen = 0 THEN
    {"MsgModel", "CText", "EndSampling", "RoleStop"}
      \cup (IF ~think_banned THEN {"CThink"} ELSE {})
  ELSE IF in_think THEN
    {"ThinkBody", "End", "MsgModel", "CText", "CTool", "EndSampling", "RoleStop"}
      \cup (IF ~think_banned THEN {"CThink"} ELSE {})
  ELSE IF grammar_mode = "Json" THEN
    IF json_ready THEN {"JsonBody", "End"} ELSE {"JsonBody"}
  ELSE IF grammar_mode = "Header" THEN
    IF header_has_tok THEN
      {"CTool", "End", "EndSampling", "RoleStop"}
    ELSE
      {"CText", "HeaderTok", "CTool", "End", "EndSampling", "RoleStop"}
        \cup (IF ~think_banned THEN {"CThink"} ELSE {})
  ELSE IF mode = 2 THEN
    {"TextBody", "End", "MsgModel", "EndSampling", "RoleStop"}
  ELSE
    {"MsgModel", "CText", "EndSampling", "RoleStop"}

GrammarAfter(tok) ==
  IF tok = "MsgModel" THEN "Header"
  ELSE IF tok \in {"CThink", "CText", "End", "EndSampling"} THEN "Idle"
  ELSE IF tok = "CTool" THEN "Json"
  ELSE grammar_mode

HeaderHasTokAfter(tok) ==
  IF tok = "HeaderTok" /\ grammar_mode = "Header" THEN TRUE
  ELSE IF tok \in {"MsgModel", "CThink", "CText", "CTool", "End", "EndSampling"} THEN FALSE
  ELSE header_has_tok

JsonReadyAfter(tok) ==
  IF tok = "JsonBody" /\ grammar_mode = "Json" THEN TRUE
  ELSE IF tok \in {"MsgModel", "CThink", "CText", "CTool", "End", "EndSampling"} THEN FALSE
  ELSE json_ready

ContinuesThinking(raw_tok) ==
  IF Bug = "false_hit_at_boundary" THEN
    ~(raw_tok \in (CloserTokens \ {"End"}))
  ELSE
    ~(raw_tok \in CloserTokens)

CapFires(raw_tok) ==
  /\ Len(forcing) = 0
  /\ in_think
  /\ req_budget > 0
  /\ (used >= eff_budget \/ MustCloseAt(close_from, seen))
  /\ ContinuesThinking(raw_tok)

ImplCloseSeq ==
  IF Bug = "close_no_msg_model" THEN
    (IF bridge_len = 0 THEN <<>> ELSE [i \in 1..bridge_len |-> "BridgeTok"]) \o <<"End">>
  ELSE
    CloseSeq

Step(raw_tok) ==
  /\ done_reason = "none"
  /\ gen < max_gen
  /\ raw_tok \in LegalRawTokens
  /\ UNCHANGED <<req_budget, max_gen, answer_room, bridge_len, eff_budget, close_from, room_clamped, post_stop_checked>>
  /\ seen' = seen + 1
  /\ gen' = gen + 1
  /\ IF Len(forcing) > 0 THEN
       LET tok == Head(forcing)
           rem == Tail(forcing)
           tb1 == ImplThinkBanned(hard_banned, req_budget, used, eff_budget, close_from, seen + 1) IN
       /\ forcing' = rem
       /\ grammar_mode' = GrammarAfter(tok)
       /\ header_has_tok' = HeaderHasTokAfter(tok)
       /\ json_ready' = JsonReadyAfter(tok)
       /\ last_committed_close_msg_model' = (Len(rem) = 0)
       /\ think_banned' = tb1
       /\ draft_ok_vec' = ImplDraftVec(Len(rem), req_budget, in_think, used, eff_budget, tb1, close_from, seen + 1)
       /\ recorded_thinking' =
            IF Bug = "bridge_in_reply_counter" /\ tok = "BridgeTok"
            THEN recorded_thinking + 1
            ELSE recorded_thinking
       /\ done_reason' =
            IF tok \in StopTokens THEN "stop"
            ELSE IF gen + 1 >= max_gen THEN "length"
            ELSE "none"
       /\ UNCHANGED <<
            in_think, entered_think, role_stopped, used, think_span_emitted,
            hard_banned, hit_at, cont_at_cap, mode, post_close_tokens,
            answer_tokens, cap_answer_tokens, cap_tool_call, published_hits,
            published_clamp, published_tool, published_cap_answer
          >>
     ELSE IF CapFires(raw_tok) THEN
       LET seq == ImplCloseSeq
           tok == Head(seq)
           rem == Tail(seq)
           tb1 == ImplThinkBanned(TRUE, req_budget, used, eff_budget, close_from, seen + 1) IN
       /\ forcing' = rem
       /\ in_think' = FALSE
       /\ mode' = 0
       /\ hard_banned' = TRUE
       /\ think_banned' = tb1
       /\ draft_ok_vec' = ImplDraftVec(Len(rem), req_budget, FALSE, used, eff_budget, tb1, close_from, seen + 1)
       /\ hit_at' = (IF hit_at = -1 THEN used ELSE hit_at)
       /\ published_hits' = (IF hit_at = -1 THEN published_hits + 1 ELSE published_hits)
       /\ cont_at_cap' = (cont_at_cap \/ ~(raw_tok \in CloserTokens))
       /\ grammar_mode' = GrammarAfter(tok)
       /\ header_has_tok' = HeaderHasTokAfter(tok)
       /\ json_ready' = JsonReadyAfter(tok)
       /\ last_committed_close_msg_model' = (Len(rem) = 0)
       /\ recorded_thinking' =
            IF Bug = "bridge_in_reply_counter" /\ tok = "BridgeTok"
            THEN recorded_thinking + 1
            ELSE recorded_thinking
       /\ done_reason' =
            IF tok \in StopTokens THEN "stop"
            ELSE IF gen + 1 >= max_gen THEN "length"
            ELSE "none"
       /\ UNCHANGED <<
            entered_think, role_stopped, used, think_span_emitted,
            post_close_tokens, answer_tokens, cap_answer_tokens,
            cap_tool_call, published_clamp, published_tool,
            published_cap_answer
          >>
     ELSE
       LET tok       == raw_tok
           opens_th  == (tok = "CThink" /\ (~in_think \/ Bug = "nested_cthink_free"))
           think_inc == ~role_stopped /\ mode = 1 /\ ~opens_th /\ ~(tok \in CloserTokens)
           new_used  == IF think_inc THEN used + 1 ELSE used
           span_inc  == ~role_stopped /\ in_think /\ ~(tok \in CloserTokens)
           body_ans  == ~role_stopped /\ mode \in {2, 3} /\ ~(tok \in (CloserTokens \cup {"CThink"}))
           tool_inc  == ~role_stopped /\ tok = "CTool" /\ ~cap_tool_call
                        /\ (hit_at # -1 \/ Bug = "cap_tool_without_hit")
           next_it   == IF role_stopped THEN in_think
                        ELSE IF tok = "CThink" THEN TRUE
                        ELSE IF tok \in CloserTokens THEN FALSE
                        ELSE in_think
           tb1       == ImplThinkBanned(hard_banned, req_budget, new_used, eff_budget, close_from, seen + 1) IN
       /\ forcing' = <<>>
       /\ last_committed_close_msg_model' = FALSE
       /\ post_close_tokens' = (IF hit_at # -1 THEN post_close_tokens + 1 ELSE post_close_tokens)
       /\ cont_at_cap' = cont_at_cap
       /\ hard_banned' = hard_banned
       /\ hit_at' = hit_at
       /\ published_hits' = published_hits
       /\ grammar_mode' = GrammarAfter(tok)
       /\ header_has_tok' = HeaderHasTokAfter(tok)
       /\ json_ready' = JsonReadyAfter(tok)
       /\ role_stopped' = (role_stopped \/ tok = "RoleStop")
       /\ in_think' = next_it
       /\ entered_think' = (IF role_stopped THEN entered_think ELSE (entered_think \/ tok = "CThink"))
       /\ mode' =
            IF role_stopped THEN mode
            ELSE IF tok = "CThink" THEN 1
            ELSE IF tok = "CText" THEN 2
            ELSE IF tok = "CTool" THEN 3
            ELSE IF tok \in {"RoleStop", "MsgModel", "End", "EndSampling"} THEN 0
            ELSE mode
       /\ used' = new_used
       /\ think_span_emitted' = (IF span_inc THEN think_span_emitted + 1 ELSE think_span_emitted)
       /\ recorded_thinking' = new_used
       /\ answer_tokens' = (IF body_ans THEN answer_tokens + 1 ELSE answer_tokens)
       /\ cap_answer_tokens' = (IF body_ans /\ hit_at # -1 THEN cap_answer_tokens + 1 ELSE cap_answer_tokens)
       /\ published_cap_answer' = (IF body_ans /\ hit_at # -1 THEN published_cap_answer + 1 ELSE published_cap_answer)
       /\ cap_tool_call' = (cap_tool_call \/ tool_inc)
       /\ published_tool' = (IF tool_inc THEN published_tool + 1 ELSE published_tool)
       /\ published_clamp' =
            IF ~role_stopped /\ room_clamped /\ ~entered_think /\ tok = "CThink"
            THEN published_clamp + 1
            ELSE IF Bug = "clamp_before_thinking" /\ room_clamped /\ published_clamp = 0
            THEN 1
            ELSE published_clamp
       /\ think_banned' = tb1
       /\ draft_ok_vec' = ImplDraftVec(0, req_budget, next_it, new_used, eff_budget, tb1, close_from, seen + 1)
       /\ done_reason' =
            IF tok \in StopTokens THEN "stop"
            ELSE IF gen + 1 >= max_gen THEN "length"
            ELSE "none"

\* Models a trailing buffered token observed on `ThinkBudget` after `RoleStop`:
\* `if self.role_stopped { return tok; }` must freeze all mode and token counts.
PostRoleStopObserve(raw_tok) ==
  /\ done_reason = "stop"
  /\ role_stopped
  /\ ~post_stop_checked
  /\ raw_tok \in {"CText", "TextBody", "CThink", "ThinkBody", "CTool"}
  /\ seen' = seen + 1
  /\ post_stop_checked' = TRUE
  /\ LET tb1 == ImplThinkBanned(hard_banned, req_budget, used, eff_budget, close_from, seen + 1) IN
     /\ think_banned' = tb1
     /\ draft_ok_vec' = ImplDraftVec(Len(forcing), req_budget, in_think, used, eff_budget, tb1, close_from, seen + 1)
  /\ UNCHANGED <<
       req_budget, max_gen, answer_room, bridge_len, eff_budget, close_from,
       room_clamped, gen, in_think, entered_think, role_stopped, used,
       think_span_emitted, recorded_thinking, hard_banned, hit_at, cont_at_cap,
       mode, forcing, grammar_mode, header_has_tok, json_ready,
       last_committed_close_msg_model, post_close_tokens, answer_tokens,
       cap_answer_tokens, cap_tool_call, published_hits, published_clamp,
       published_tool, published_cap_answer, done_reason
     >>

StutterWhenDone ==
  /\ done_reason # "none"
  /\ UNCHANGED vars

Next ==
  \/ \E raw_tok \in Tokens : Step(raw_tok)
  \/ \E raw_tok \in {"CText", "TextBody", "CThink", "ThinkBody", "CTool"} : PostRoleStopObserve(raw_tok)
  \/ StutterWhenDone

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Invariants (every conjunct backed by a reversed witness `.cfg` or mutant)
\* ---------------------------------------------------------------------------

TypeOK ==
  /\ req_budget \in Budgets
  /\ max_gen \in MaxGens
  /\ answer_room \in AnswerRooms
  /\ bridge_len \in BridgeLens
  /\ eff_budget \in 0..Max(1, MAX_BUDGET)
  /\ close_from \in 0..UNBOUNDED_CF
  /\ room_clamped \in BOOLEAN
  /\ seen \in 0..(max_gen + 1)
  /\ gen \in 0..max_gen
  /\ in_think \in BOOLEAN
  /\ entered_think \in BOOLEAN
  /\ role_stopped \in BOOLEAN
  /\ post_stop_checked \in BOOLEAN
  /\ used \in 0..max_gen
  /\ think_span_emitted \in 0..max_gen
  /\ recorded_thinking \in 0..(max_gen + MAX_BRIDGE)
  /\ hard_banned \in BOOLEAN
  /\ think_banned \in BOOLEAN
  /\ draft_ok_vec \in [DraftKs -> BOOLEAN]
  /\ hit_at \in -1..max_gen
  /\ cont_at_cap \in BOOLEAN
  /\ mode \in 0..3
  /\ Len(forcing) <= MAX_BRIDGE + 2
  /\ grammar_mode \in GrammarModes
  /\ header_has_tok \in BOOLEAN
  /\ json_ready \in BOOLEAN
  /\ last_committed_close_msg_model \in BOOLEAN
  /\ post_close_tokens \in 0..max_gen
  /\ answer_tokens \in 0..max_gen
  /\ cap_answer_tokens \in 0..max_gen
  /\ cap_tool_call \in BOOLEAN
  /\ published_hits \in 0..1
  /\ published_clamp \in 0..1
  /\ published_tool \in 0..1
  /\ published_cap_answer \in 0..max_gen
  /\ done_reason \in DoneReasons

\* 1. Under an active thinking cap (`req_budget > 0`), hitting `max_gen`
\*    (`done_reason = "length"`) never strands the turn inside thinking
\*    (`ThinkCapReentryHole`, `ThinkCapTinyMaxGenHole`) or mid-forced-close
\*    (`ThinkCapIgnoreBridgeLen`), and preserves at least `Room` post-close
\*    tokens on every capped turn (`ThinkCapThirdCap`).
NoDeadThinkingAtStop ==
  (req_budget > 0 /\ done_reason = "length") =>
    /\ ~in_think
    /\ Len(forcing) = 0
    /\ (hit_at # -1 => post_close_tokens >= Room)

ExpectedHardBanned ==
  (req_budget > 0 /\ FirstMsgLimit = 0) \/ hit_at # -1

ExpectedThinkBanned ==
  ExpectedHardBanned \/ (req_budget > 0 /\ (used >= eff_budget \/ ~MayOpenAt(SpecCloseFrom, seen)))

SpecDraftOk(k) ==
  /\ Len(forcing) = 0
  /\ (req_budget = 0 \/
       IF in_think THEN
         used + k < eff_budget /\ ~MustCloseAt(SpecCloseFrom, seen + k) /\ (ExpectedThinkBanned \/ MayOpenAt(SpecCloseFrom, seen + k))
       ELSE
         ExpectedThinkBanned \/
           (used + (k - 1) < eff_budget /\ MayOpenAt(SpecCloseFrom, seen + k)))

\* 2. `think_banned` matches the exact output-position `Room` (`Min(answer_room, max_gen \div 2)`)
\*    and budget boundary (`ThinkCapNoHalfCap`), and `draft_ok(1..4)` matches the exact
\*    multi-token verify boundary condition (`ThinkCapDraftBoundaryHole`).
ThinkBanAndDraftExact ==
  /\ think_banned = ExpectedThinkBanned
  /\ draft_ok_vec = [k \in DraftKs |-> SpecDraftOk(k)]

\* 3. `think_budget_hits` fires iff continued thinking hit the budget or room limit
\*    (`ThinkCapFalseHitAtBoundary`), and `cap_tool_call` / `think_cap_tool_calls`
\*    fires only after a cap hit (`ThinkCapToolWithoutHit`).
CapHitOnlyOnContinuedThinking ==
  /\ (published_hits = 1 <=> cont_at_cap)
  /\ (hit_at # -1 <=> cont_at_cap)
  /\ (published_tool = 1 <=> cap_tool_call)
  /\ (cap_tool_call => hit_at # -1)

\* 4. Forced bridge tokens never leak into `thinking_tokens` (`ThinkCapBridgeCounted`),
\*    every token emitted inside an open thinking span (including nested `<|content_thinking|>`)
\*    counts against `used` and stays `<= eff_budget` (`ThinkCapNestedCThinkFree`),
\*    and `think_cap_answer_tokens` tracks post-cap answer/tool body tokens only.
BridgeCountedAsNeither ==
  /\ recorded_thinking = used
  /\ think_span_emitted = used
  /\ (req_budget > 0 => think_span_emitted <= eff_budget)
  /\ published_cap_answer = cap_answer_tokens
  /\ (hit_at = -1 => cap_answer_tokens = 0)

\* 5. `think_cap_room_clamped` publishes iff the turn entered `<|content_thinking|>`
\*    under a strictly lowered budget (`FirstMsgLimit < req_budget`, `FirstMsgLimit >= 1`)
\*    (`ThinkCapEagerClamp`, `ThinkCapClampLeBoundary`).
ClampCountedOnlyOnThinking ==
  published_clamp = 1 <=>
    (entered_think /\ req_budget > 0 /\ FirstMsgLimit >= 1 /\ FirstMsgLimit < req_budget)

\* 6. Immediately when the forced close finishes, `ToolCallGrammar` is in `"Header"`
\*    mode, thinking is closed, and `hard_banned` is latched (`ThinkCapCloseNoMsgModel`).
GrammarHeaderOnCloseDone ==
  last_committed_close_msg_model =>
    /\ grammar_mode = "Header"
    /\ ~in_think
    /\ hard_banned
    /\ Len(forcing) = 0

\* Non-vacuity reachability witness negated in `ThinkCapReach.cfg`: reaches a
\* multi-message turn that opens after text under a clamped budget with a
\* non-empty bridge, hits the cap, opens a tool call, and emits JSON body tokens.
NoCapToolAnswerReached ==
  ~(published_hits = 1
    /\ bridge_len > 0
    /\ cap_tool_call
    /\ cap_answer_tokens >= 1
    /\ published_clamp = 1
    /\ answer_tokens > cap_answer_tokens)
=============================================================================
