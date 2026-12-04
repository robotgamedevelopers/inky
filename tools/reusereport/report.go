package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"regexp"
	"sort"
	"strings"
)

// Filter selects the benchmark's requests: a recorded_at_ms window [SinceMs, UntilMs) and the card ids that
// belong to it (IDPrefix, IDs; either one matching links a request). With neither set, every request carrying a
// card id the client sent is linked, and the recorder's anonymous ids (card-<16 hex>-<seq>) are not.
type Filter struct {
	SinceMs  int64
	UntilMs  int64 // 0 = no upper bound
	IDPrefix string
	IDs      map[string]bool
}

func (f Filter) inWindow(ms int64) bool {
	return ms >= f.SinceMs && (f.UntilMs == 0 || ms < f.UntilMs)
}

var anonymousCardID = regexp.MustCompile(`^card-[0-9a-f]{16}-[0-9]+$`)

func (f Filter) linked(cardID string) bool {
	if cardID == "" {
		return false
	}
	if f.IDPrefix == "" && f.IDs == nil {
		return !anonymousCardID.MatchString(cardID)
	}
	return (f.IDPrefix != "" && strings.HasPrefix(cardID, f.IDPrefix)) || f.IDs[cardID]
}

// rawRecord is the part of an inky record line (src/record.rs, RecordEntry::to_json) the report reads; the
// request body is never decoded into it.
type rawRecord struct {
	RecordedAtMs *int64       `json:"recorded_at_ms"`
	CardID       *string      `json:"card_id"`
	TurnIndex    uint64       `json:"turn_index"`
	Response     *rawResponse `json:"response"`
}

type rawResponse struct {
	PromptTokens   *int64          `json:"prompt_tokens"`
	StatusCode     *int64          `json:"status_code"`
	FinishReason   string          `json:"finish_reason"`
	DeliveryStatus string          `json:"delivery_status"`
	Reuse          json.RawMessage `json:"reuse"`
}

type rawReuse struct {
	Source        string `json:"source"`
	CommonPrefix  *int64 `json:"common_prefix"`
	RestoreAt     *int64 `json:"restore_at"`
	PrefilledRows *int64 `json:"prefilled_rows"`
	RestoreMs     *int64 `json:"restore_ms"`
	OwnerBound    *bool  `json:"owner_bound"`
}

type entry struct {
	at      int64
	turn    uint64
	seq     int
	card    string
	prompt  *int64
	status  int64
	finish  string
	deliver string
	reuse   *rawReuse
}

// Dist is a distribution of non-negative integers: count, nearest-rank p10/p50/p90, and max.
type Dist struct {
	Count int   `json:"count"`
	P10   int64 `json:"p10"`
	P50   int64 `json:"p50"`
	P90   int64 `json:"p90"`
	Max   int64 `json:"max"`
}

func distOf(v []int64) Dist {
	if len(v) == 0 {
		return Dist{}
	}
	s := append([]int64(nil), v...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return Dist{Count: len(s), P10: rank(s, 10), P50: rank(s, 50), P90: rank(s, 90), Max: s[len(s)-1]}
}

// rank is the nearest-rank percentile of a sorted, non-empty slice.
func rank(s []int64, p float64) int64 {
	k := int(math.Ceil(p / 100 * float64(len(s))))
	if k < 1 {
		k = 1
	}
	return s[k-1]
}

// Input counts what was read, before any filter.
type Input struct {
	Files       int `json:"files"`
	Lines       int `json:"lines"`
	Malformed   int `json:"malformed"`
	OutOfWindow int `json:"out_of_window"`
}

// Requests splits the in-window requests. Linked requests are, in recorded order, a first turn (the card's first
// request in the window), a return (a later one), cancelled (499, finish_reason or delivery cancelled/failed) or
// an error (any other non-2xx); every linked request, whatever its outcome, marks its card seen.
type Requests struct {
	Total      int `json:"total"`
	FirstTurns int `json:"first_turns"`
	Returns    int `json:"returns"`
	Cancelled  int `json:"cancelled"`
	Errors     int `json:"errors"`
	Unlinked   int `json:"unlinked"`
	Cards      int `json:"cards"`
}

// Coverage counts linked requests that carry response.reuse against those missing it.
type Coverage struct {
	WithReuse    int `json:"with_reuse"`
	MissingReuse int `json:"missing_reuse"`
	// Successful returns, the population the reuse block summarizes.
	ReturnsWithReuse    int `json:"returns_with_reuse"`
	ReturnsMissingReuse int `json:"returns_missing_reuse"`
}

// Sources counts response.reuse.source.
type Sources struct {
	Exact  int `json:"exact"`
	Approx int `json:"approx"`
	Spill  int `json:"spill"`
	None   int `json:"none"`
	Other  int `json:"other"`
}

// ReturnReuse summarizes covered successful returns. A hit is a positive restore position; owner_bound alone is
// not one. LaneReadyMs is the record's restore_ms (match, bind and prep).
type ReturnReuse struct {
	Returns     int     `json:"returns"`
	BySource    Sources `json:"by_source"`
	Hits        int     `json:"hits"`
	HitFraction float64 `json:"hit_fraction"`
	OwnerBound  int     `json:"owner_bound"`
	// The joint condition: source approx, owner_bound true and restore_at > 0 (BySource.Approx and Hits are marginals).
	OwnerLocalRestores int  `json:"owner_local_restores"`
	CommonPrefix       Dist `json:"common_prefix"`
	RestoreAt          Dist `json:"restore_at"`
	PrefilledRows      Dist `json:"prefilled_rows"`
	LaneReadyMs        Dist `json:"lane_ready_ms"`
	// Prompt rows avoided: sum(min(restore_at, prompt_tokens)) / sum(prompt_tokens), over returns carrying both.
	RowsAvoidedReturns  int     `json:"rows_avoided_returns"`
	PromptRows          int64   `json:"prompt_rows"`
	RowsAvoided         int64   `json:"rows_avoided"`
	RowsAvoidedFraction float64 `json:"rows_avoided_fraction"`
}

// Report is the whole output: numbers only, never an id, a token or text.
type Report struct {
	SinceMs  int64       `json:"since_ms"`
	UntilMs  int64       `json:"until_ms"`
	Input    Input       `json:"input"`
	Requests Requests    `json:"requests"`
	Coverage Coverage    `json:"coverage"`
	Reuse    ReturnReuse `json:"return_reuse"`
}

// Collector reads record lines and builds the report.
type Collector struct {
	f       Filter
	in      Input
	entries []entry
}

func NewCollector(f Filter) *Collector { return &Collector{f: f} }

// Read consumes one record file's lines. Lines that are not a record (a torn tail, a blank, a non-object) are
// counted as malformed and skipped.
func (c *Collector) Read(r io.Reader) error {
	c.in.Files++
	br := bufio.NewReaderSize(r, 1<<20)
	for {
		line, err := br.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			c.in.Lines++
			c.add(line)
		}
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

func (c *Collector) add(line []byte) {
	var rec rawRecord
	if json.Unmarshal(line, &rec) != nil || rec.RecordedAtMs == nil || rec.Response == nil || rec.Response.StatusCode == nil {
		c.in.Malformed++
		return
	}
	if !c.f.inWindow(*rec.RecordedAtMs) {
		c.in.OutOfWindow++
		return
	}
	e := entry{
		at:      *rec.RecordedAtMs,
		turn:    rec.TurnIndex,
		seq:     len(c.entries),
		prompt:  rec.Response.PromptTokens,
		status:  *rec.Response.StatusCode,
		finish:  rec.Response.FinishReason,
		deliver: rec.Response.DeliveryStatus,
	}
	if rec.CardID != nil {
		e.card = *rec.CardID
	}
	if raw := bytes.TrimSpace(rec.Response.Reuse); len(raw) > 0 && raw[0] == '{' {
		var ru rawReuse
		if json.Unmarshal(raw, &ru) == nil {
			e.reuse = &ru
		}
	}
	c.entries = append(c.entries, e)
}

func (e entry) cancelled() bool {
	return e.status == 499 || e.finish == "cancelled" || e.deliver == "failed"
}

// Report classifies the collected requests in recorded order (recorded_at_ms, then turn_index, then read order).
func (c *Collector) Report() Report {
	es := append([]entry(nil), c.entries...)
	sort.SliceStable(es, func(i, j int) bool {
		if es[i].at != es[j].at {
			return es[i].at < es[j].at
		}
		if es[i].turn != es[j].turn {
			return es[i].turn < es[j].turn
		}
		return es[i].seq < es[j].seq
	})
	rep := Report{SinceMs: c.f.SinceMs, UntilMs: c.f.UntilMs, Input: c.in}
	seen := map[string]bool{}
	var prefix, restore, prefilled, ready []int64
	rr := &rep.Reuse
	for _, e := range es {
		rep.Requests.Total++
		if !c.f.linked(e.card) {
			rep.Requests.Unlinked++
			continue
		}
		if e.reuse != nil {
			rep.Coverage.WithReuse++
		} else {
			rep.Coverage.MissingReuse++
		}
		isReturn := seen[e.card]
		seen[e.card] = true
		switch {
		case e.cancelled():
			rep.Requests.Cancelled++
			continue
		case e.status < 200 || e.status > 299:
			rep.Requests.Errors++
			continue
		case !isReturn:
			rep.Requests.FirstTurns++
			continue
		}
		rep.Requests.Returns++
		if e.reuse == nil {
			rep.Coverage.ReturnsMissingReuse++
			continue
		}
		rep.Coverage.ReturnsWithReuse++
		ru := e.reuse
		rr.Returns++
		switch ru.Source {
		case "exact":
			rr.BySource.Exact++
		case "approx":
			rr.BySource.Approx++
		case "spill":
			rr.BySource.Spill++
		case "none":
			rr.BySource.None++
		default:
			rr.BySource.Other++
		}
		if ru.RestoreAt != nil && *ru.RestoreAt > 0 {
			rr.Hits++
		}
		if ru.OwnerBound != nil && *ru.OwnerBound {
			rr.OwnerBound++
		}
		if ru.Source == "approx" && ru.OwnerBound != nil && *ru.OwnerBound && ru.RestoreAt != nil && *ru.RestoreAt > 0 {
			rr.OwnerLocalRestores++
		}
		prefix = appendSet(prefix, ru.CommonPrefix)
		restore = appendSet(restore, ru.RestoreAt)
		prefilled = appendSet(prefilled, ru.PrefilledRows)
		ready = appendSet(ready, ru.RestoreMs)
		if ru.RestoreAt != nil && e.prompt != nil && *e.prompt > 0 {
			rr.RowsAvoidedReturns++
			rr.PromptRows += *e.prompt
			rr.RowsAvoided += max(0, min(*ru.RestoreAt, *e.prompt))
		}
	}
	rep.Requests.Cards = len(seen)
	rr.CommonPrefix = distOf(prefix)
	rr.RestoreAt = distOf(restore)
	rr.PrefilledRows = distOf(prefilled)
	rr.LaneReadyMs = distOf(ready)
	if rr.Returns > 0 {
		rr.HitFraction = float64(rr.Hits) / float64(rr.Returns)
	}
	if rr.PromptRows > 0 {
		rr.RowsAvoidedFraction = float64(rr.RowsAvoided) / float64(rr.PromptRows)
	}
	return rep
}

func appendSet(v []int64, x *int64) []int64 {
	if x == nil {
		return v
	}
	return append(v, *x)
}

// TSV renders the short metric<TAB>value summary.
func (r Report) TSV() string {
	var b strings.Builder
	row := func(k string, v any) { fmt.Fprintf(&b, "%s\t%v\n", k, v) }
	frac := func(x float64) string { return fmt.Sprintf("%.4f", x) }
	b.WriteString("metric\tvalue\n")
	row("since_ms", r.SinceMs)
	row("until_ms", r.UntilMs)
	row("malformed_lines", r.Input.Malformed)
	row("requests", r.Requests.Total)
	row("first_turns", r.Requests.FirstTurns)
	row("returns", r.Requests.Returns)
	row("cancelled", r.Requests.Cancelled)
	row("errors", r.Requests.Errors)
	row("unlinked", r.Requests.Unlinked)
	row("cards", r.Requests.Cards)
	row("reuse_present", r.Coverage.WithReuse)
	row("reuse_missing", r.Coverage.MissingReuse)
	rr := r.Reuse
	row("covered_returns", rr.Returns)
	row("source_exact", rr.BySource.Exact)
	row("source_approx", rr.BySource.Approx)
	row("source_spill", rr.BySource.Spill)
	row("source_none", rr.BySource.None)
	row("hits", rr.Hits)
	row("hit_fraction", frac(rr.HitFraction))
	row("owner_local_restores", rr.OwnerLocalRestores)
	row("restore_at_p50", rr.RestoreAt.P50)
	row("prefilled_rows_p50", rr.PrefilledRows.P50)
	row("lane_ready_ms_p50", rr.LaneReadyMs.P50)
	row("lane_ready_ms_p90", rr.LaneReadyMs.P90)
	row("rows_avoided_fraction", frac(rr.RowsAvoidedFraction))
	return b.String()
}
