package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// rec builds one synthetic record line shaped as src/record.rs RecordEntry::to_json writes it.
type rec struct {
	at      int64
	card    string // "" = the key is absent
	turn    uint64
	status  int
	finish  string
	deliver string
	prompt  int64
	reuse   string // raw JSON for response.reuse; "" = absent
}

func (r rec) line() string {
	status := r.status
	if status == 0 {
		status = 200
	}
	finish := r.finish
	if finish == "" {
		finish = "stop"
	}
	resp := map[string]any{
		"prompt_tokens": r.prompt, "completion_tokens": 4, "ttft_ms": 5, "total_ms": 9, "queue_ms": 0,
		"prefill_ms": 3, "decode_ms": 4, "finish_reason": finish, "status_code": status,
	}
	if r.deliver != "" {
		resp["delivery_status"] = r.deliver
	}
	if r.reuse != "" {
		resp["reuse"] = json.RawMessage(r.reuse)
	}
	m := map[string]any{
		"schema_version": 1, "recorded_at_ms": r.at, "turn_index": r.turn, "endpoint": "/v1/chat/completions",
		"request":  map[string]any{"messages": []any{map[string]any{"role": "user", "content": "secret text " + r.card}}},
		"response": resp,
	}
	if r.card != "" {
		m["card_id"] = r.card
	}
	b, _ := json.Marshal(m)
	return string(b) + "\n"
}

func reuse(src string, prefix, at, rows, ms int64, owner bool) string {
	b, _ := json.Marshal(map[string]any{"source": src, "common_prefix": prefix, "restore_at": at,
		"prefilled_rows": rows, "restore_ms": ms, "owner_bound": owner})
	return string(b)
}

func lines(rs ...rec) string {
	var b strings.Builder
	for _, r := range rs {
		b.WriteString(r.line())
	}
	return b.String()
}

func run(t *testing.T, f Filter, input string) Report {
	t.Helper()
	c := NewCollector(f)
	if err := c.Read(strings.NewReader(input)); err != nil {
		t.Fatal(err)
	}
	return c.Report()
}

func TestSplits(t *testing.T) {
	ex := reuse("exact", 100, 100, 20, 3, true)
	cases := []struct {
		name string
		f    Filter
		in   string
		want Requests
		cov  Coverage
	}{
		{
			name: "first then returns",
			f:    Filter{IDPrefix: "sb-1-"},
			in: lines(rec{at: 10, card: "sb-1-a", reuse: ex}, rec{at: 20, card: "sb-1-a", turn: 1, reuse: ex},
				rec{at: 30, card: "sb-1-a", turn: 2, reuse: ex}, rec{at: 15, card: "sb-1-b", reuse: ex}),
			want: Requests{Total: 4, FirstTurns: 2, Returns: 2, Cards: 2},
			cov:  Coverage{WithReuse: 4, ReturnsWithReuse: 2},
		},
		{
			name: "order is recorded time, not file order",
			f:    Filter{IDPrefix: "sb-1-"},
			in:   lines(rec{at: 20, card: "sb-1-a", turn: 1, reuse: ex}, rec{at: 10, card: "sb-1-a", reuse: ex}),
			want: Requests{Total: 2, FirstTurns: 1, Returns: 1, Cards: 1},
			cov:  Coverage{WithReuse: 2, ReturnsWithReuse: 1},
		},
		{
			name: "cancelled by 499, by finish marker and by failed delivery; a cancel still marks the card seen",
			f:    Filter{IDPrefix: "sb-1-"},
			in: lines(rec{at: 10, card: "sb-1-a", status: 499, finish: "cancelled", deliver: "failed"},
				rec{at: 11, card: "sb-1-b", finish: "cancelled"}, rec{at: 12, card: "sb-1-c", deliver: "failed"},
				rec{at: 20, card: "sb-1-a", turn: 1, reuse: ex}),
			want: Requests{Total: 4, Cancelled: 3, Returns: 1, Cards: 3},
			cov:  Coverage{WithReuse: 1, MissingReuse: 3, ReturnsWithReuse: 1},
		},
		{
			name: "other errors are their own split",
			f:    Filter{IDPrefix: "sb-1-"},
			in:   lines(rec{at: 10, card: "sb-1-a", status: 503, finish: "error"}, rec{at: 20, card: "sb-1-a", turn: 1}),
			want: Requests{Total: 2, Errors: 1, Returns: 1, Cards: 1},
			cov:  Coverage{MissingReuse: 2, ReturnsMissingReuse: 1},
		},
		{
			name: "unlinked: no card id, another prefix",
			f:    Filter{IDPrefix: "sb-1-"},
			in:   lines(rec{at: 10}, rec{at: 11, card: "sb-2-a"}, rec{at: 12, card: "sb-1-a"}),
			want: Requests{Total: 3, Unlinked: 2, FirstTurns: 1, Cards: 1},
			cov:  Coverage{MissingReuse: 1},
		},
		{
			name: "ids file links listed ids only, alongside the prefix",
			f:    Filter{IDPrefix: "sb-1-", IDs: map[string]bool{"x7": true}},
			in:   lines(rec{at: 10, card: "x7"}, rec{at: 11, card: "x8"}, rec{at: 12, card: "sb-1-q"}),
			want: Requests{Total: 3, Unlinked: 1, FirstTurns: 2, Cards: 2},
			cov:  Coverage{MissingReuse: 2},
		},
		{
			name: "no filter: the recorder's anonymous ids are unlinked",
			f:    Filter{},
			in:   lines(rec{at: 10, card: "card-0123456789abcdef-4"}, rec{at: 11, card: "card-mine"}),
			want: Requests{Total: 2, Unlinked: 1, FirstTurns: 1, Cards: 1},
			cov:  Coverage{MissingReuse: 1},
		},
		{
			name: "window is [since, until): a card first seen before it counts its first in-window request as first",
			f:    Filter{SinceMs: 100, UntilMs: 200, IDPrefix: "sb-1-"},
			in: lines(rec{at: 99, card: "sb-1-a"}, rec{at: 100, card: "sb-1-a", turn: 1},
				rec{at: 199, card: "sb-1-a", turn: 2}, rec{at: 200, card: "sb-1-a", turn: 3}),
			want: Requests{Total: 2, FirstTurns: 1, Returns: 1, Cards: 1},
			cov:  Coverage{MissingReuse: 2, ReturnsMissingReuse: 1},
		},
		{
			name: "missing reuse field and null reuse both count as missing",
			f:    Filter{IDPrefix: "sb-1-"},
			in: lines(rec{at: 10, card: "sb-1-a"}, rec{at: 20, card: "sb-1-a", turn: 1, reuse: "null"},
				rec{at: 30, card: "sb-1-a", turn: 2, reuse: ex}),
			want: Requests{Total: 3, FirstTurns: 1, Returns: 2, Cards: 1},
			cov:  Coverage{WithReuse: 1, MissingReuse: 2, ReturnsWithReuse: 1, ReturnsMissingReuse: 1},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := run(t, tc.f, tc.in)
			if r.Requests != tc.want {
				t.Errorf("requests = %+v, want %+v", r.Requests, tc.want)
			}
			if r.Coverage != tc.cov {
				t.Errorf("coverage = %+v, want %+v", r.Coverage, tc.cov)
			}
		})
	}
}

func TestMalformedAndWindowInput(t *testing.T) {
	in := lines(rec{at: 5, card: "sb-a"}, rec{at: 50, card: "sb-a"}) +
		"not json\n" + `{"recorded_at_ms":7}` + "\n\n" + `{"schema_version":1,"recorded_at_ms":12,"card_id":"to`
	r := run(t, Filter{SinceMs: 10, IDPrefix: "sb-"}, in)
	want := Input{Files: 1, Lines: 5, Malformed: 3, OutOfWindow: 1}
	if r.Input != want {
		t.Fatalf("input = %+v, want %+v", r.Input, want)
	}
}

func TestReturnReuse(t *testing.T) {
	f := Filter{IDPrefix: "p-"}
	first := func(card string) rec {
		return rec{at: 1, card: card, prompt: 100, reuse: reuse("none", 0, 0, 100, 1, true)}
	}
	cases := []struct {
		name string
		in   string
		want func(t *testing.T, rr ReturnReuse)
	}{
		{
			name: "sources, hits, owner bound alone is not a hit",
			in: lines(first("p-a"), first("p-b"), first("p-c"), first("p-d"),
				rec{at: 2, card: "p-a", turn: 1, prompt: 200, reuse: reuse("exact", 100, 100, 100, 2, true)},
				rec{at: 2, card: "p-b", turn: 1, prompt: 200, reuse: reuse("approx", 150, 150, 50, 4, true)},
				rec{at: 2, card: "p-c", turn: 1, prompt: 200, reuse: reuse("spill", 0, 120, 80, 30, false)},
				rec{at: 2, card: "p-d", turn: 1, prompt: 200, reuse: reuse("none", 0, 0, 200, 1, true)},
				rec{at: 3, card: "p-d", turn: 2, prompt: 300, reuse: `{"source":"later"}`}),
			want: func(t *testing.T, rr ReturnReuse) {
				if rr.Returns != 5 || rr.BySource != (Sources{Exact: 1, Approx: 1, Spill: 1, None: 1, Other: 1}) {
					t.Errorf("returns %d sources %+v", rr.Returns, rr.BySource)
				}
				if rr.Hits != 3 || rr.OwnerBound != 3 || rr.HitFraction != 0.6 {
					t.Errorf("hits %d owner %d frac %v", rr.Hits, rr.OwnerBound, rr.HitFraction)
				}
				if rr.RestoreAt.Count != 4 || rr.CommonPrefix.Count != 4 || rr.LaneReadyMs.Max != 30 {
					t.Errorf("dists %+v %+v %+v", rr.RestoreAt, rr.CommonPrefix, rr.LaneReadyMs)
				}
				// 100+150+120+0 rows avoided of 800 prompt rows; the partial record has no restore_at.
				if rr.RowsAvoidedReturns != 4 || rr.PromptRows != 800 || rr.RowsAvoided != 370 {
					t.Errorf("rows %d %d %d", rr.RowsAvoidedReturns, rr.PromptRows, rr.RowsAvoided)
				}
				if rr.RowsAvoidedFraction != 370.0/800.0 {
					t.Errorf("fraction %v", rr.RowsAvoidedFraction)
				}
			},
		},
		{
			name: "first turns, cancelled and failed returns stay out",
			in: lines(rec{at: 1, card: "p-a", prompt: 100, reuse: reuse("exact", 50, 50, 50, 1, false)},
				rec{at: 2, card: "p-a", turn: 1, status: 499, finish: "cancelled", reuse: reuse("exact", 90, 90, 10, 1, true)},
				rec{at: 3, card: "p-a", turn: 2, status: 500, finish: "error", reuse: reuse("exact", 90, 90, 10, 1, true)}),
			want: func(t *testing.T, rr ReturnReuse) {
				if rr.Returns != 0 || rr.Hits != 0 || rr.RestoreAt.Count != 0 || rr.RowsAvoidedFraction != 0 {
					t.Errorf("%+v", rr)
				}
			},
		},
		{
			name: "restore beyond the prompt is clamped to it",
			in: lines(first("p-a"),
				rec{at: 2, card: "p-a", turn: 1, prompt: 50, reuse: reuse("exact", 80, 80, 0, 1, false)}),
			want: func(t *testing.T, rr ReturnReuse) {
				if rr.RowsAvoided != 50 || rr.RowsAvoidedFraction != 1 {
					t.Errorf("%d %v", rr.RowsAvoided, rr.RowsAvoidedFraction)
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { tc.want(t, run(t, f, tc.in).Reuse) })
	}
}

func TestPercentiles(t *testing.T) {
	seq := func(n int) []int64 {
		v := make([]int64, n)
		for i := range v {
			v[i] = int64(n - i) // reversed: distOf must sort
		}
		return v
	}
	cases := []struct {
		name string
		in   []int64
		want Dist
	}{
		{"empty", nil, Dist{}},
		{"one", []int64{7}, Dist{Count: 1, P10: 7, P50: 7, P90: 7, Max: 7}},
		{"two", []int64{9, 1}, Dist{Count: 2, P10: 1, P50: 1, P90: 9, Max: 9}},
		{"ten", seq(10), Dist{Count: 10, P10: 1, P50: 5, P90: 9, Max: 10}},
		{"hundred", seq(100), Dist{Count: 100, P10: 10, P50: 50, P90: 90, Max: 100}},
		{"eleven", seq(11), Dist{Count: 11, P10: 2, P50: 6, P90: 10, Max: 11}},
		{"ties", []int64{0, 0, 0, 5}, Dist{Count: 4, P10: 0, P50: 0, P90: 5, Max: 5}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := distOf(tc.in); got != tc.want {
				t.Errorf("got %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestCLIFilesAndNoTextOut(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	ex := reuse("exact", 100, 100, 20, 3, true)
	write("cards-20261201.jsonl.1", lines(rec{at: 100, card: "sb-r1-secretcard", prompt: 120, reuse: ex}))
	write("cards-20261201.jsonl", lines(rec{at: 150, card: "sb-r1-secretcard", turn: 1, prompt: 200, reuse: ex},
		rec{at: 160, card: "other-secretcard", reuse: ex}))
	write("notes.txt", lines(rec{at: 150, card: "sb-r1-z"}))
	if err := os.Symlink(filepath.Join(dir, "cards-20261201.jsonl"), filepath.Join(dir, "cards-link.jsonl")); err != nil {
		t.Fatal(err)
	}
	ids := filepath.Join(t.TempDir(), "ids")
	os.WriteFile(ids, []byte("\nlisted-secretcard\n"), 0o600)
	out := t.TempDir()
	jsonPath, tsvPath := filepath.Join(out, "reuse.json"), filepath.Join(out, "reuse.tsv")
	args := []string{"--records", dir, "--since-ms", "100", "--until-ms", "1000", "--id-prefix", "sb-r1-",
		"--ids-file", ids, "--out-json", jsonPath, "--out-tsv", tsvPath}
	var stdout, stderr bytes.Buffer
	if code := runCLI(args, &stdout, &stderr); code != 0 {
		t.Fatalf("exit %d: %s", code, stderr.String())
	}
	js, _ := os.ReadFile(jsonPath)
	tsv, _ := os.ReadFile(tsvPath)
	var rep Report
	if err := json.Unmarshal(js, &rep); err != nil {
		t.Fatal(err)
	}
	if rep.Input.Files != 2 || rep.Requests != (Requests{Total: 3, FirstTurns: 1, Returns: 1, Unlinked: 1, Cards: 1}) {
		t.Fatalf("input %+v requests %+v", rep.Input, rep.Requests)
	}
	if rep.Reuse.Hits != 1 || rep.Reuse.RowsAvoidedFraction != 0.5 {
		t.Fatalf("reuse %+v", rep.Reuse)
	}
	for _, b := range [][]byte{js, tsv, stdout.Bytes(), stderr.Bytes()} {
		if bytes.Contains(b, []byte("secret")) || bytes.Contains(b, []byte("sb-r1")) {
			t.Fatalf("output carries an id or text: %s", b)
		}
	}
	for _, p := range []string{jsonPath, tsvPath} {
		if st, _ := os.Stat(p); st.Mode().Perm() != 0o600 {
			t.Fatalf("%s mode %v", p, st.Mode().Perm())
		}
	}
	// An existing output is refused, never overwritten.
	if code := runCLI(args, &stdout, &stderr); code == 0 {
		t.Fatal("second run over existing outputs succeeded")
	}
	// A single file works; stdout carries the JSON.
	stdout.Reset()
	if code := runCLI([]string{"--records", filepath.Join(dir, "cards-20261201.jsonl"), "--id-prefix", "sb-r1-"}, &stdout, &stderr); code != 0 {
		t.Fatalf("exit %d", code)
	}
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil || rep.Requests.FirstTurns != 1 {
		t.Fatalf("stdout report %v %+v", err, rep.Requests)
	}
}

func TestCLIRefusesBadArgs(t *testing.T) {
	for _, args := range [][]string{
		{},
		{"--records", "x", "--since-ms", "10", "--until-ms", "10"},
		{"--records", "x", "extra"},
		{"--records", filepath.Join(t.TempDir(), "missing")},
	} {
		var o, e bytes.Buffer
		if code := runCLI(args, &o, &e); code == 0 {
			t.Errorf("%v: exit 0", args)
		}
	}
}

func TestOwnerLocalRestores(t *testing.T) {
	first := rec{at: 1, card: "sb-1-a", reuse: reuse("none", 0, 0, 10, 1, false)}
	cases := []struct {
		name  string
		reuse string
		want  int
	}{
		{"approx, owner_bound false", reuse("approx", 50, 50, 5, 2, false), 0},
		{"approx at restore_at 0, owner_bound true", reuse("approx", 50, 0, 5, 2, true), 0},
		{"exact hit, owner_bound true", reuse("exact", 100, 100, 5, 2, true), 0},
		{"owner-local restore", reuse("approx", 50, 50, 5, 2, true), 1},
	}
	all := []rec{first}
	for i, c := range cases {
		r := run(t, Filter{IDPrefix: "sb-1-"}, lines(first, rec{at: 2, card: "sb-1-a", turn: 1, reuse: c.reuse}))
		if got := r.Reuse.OwnerLocalRestores; got != c.want {
			t.Errorf("%s: owner_local_restores = %d, want %d", c.name, got, c.want)
		}
		all = append(all, rec{at: int64(10 + i), card: "sb-1-a", turn: uint64(i + 1), reuse: c.reuse})
	}
	r := run(t, Filter{IDPrefix: "sb-1-"}, lines(all...))
	if r.Reuse.OwnerLocalRestores != 1 || r.Reuse.BySource.Approx != 3 || r.Reuse.Hits != 3 || r.Reuse.OwnerBound != 3 {
		t.Errorf("joint vs marginals: %+v", r.Reuse)
	}
	if !strings.Contains(r.TSV(), "owner_local_restores\t1\n") {
		t.Errorf("TSV lacks owner_local_restores:\n%s", r.TSV())
	}
	js, _ := json.Marshal(r)
	if !strings.Contains(string(js), `"owner_local_restores":1`) {
		t.Errorf("JSON lacks owner_local_restores: %s", js)
	}
}

// Schema v2 rows (src/record.rs SCHEMA_VERSION 2) add output, sampling and adapter_id; the report reads them as
// it reads v1 rows and never carries the generated text out.
func TestSchemaV2RowsCountLikeV1(t *testing.T) {
	v2 := func(r rec) string {
		var m map[string]any
		if err := json.Unmarshal([]byte(r.line()), &m); err != nil {
			t.Fatal(err)
		}
		m["schema_version"] = 2
		m["adapter_id"] = nil
		m["sampling"] = map[string]any{"temperature": 0.7, "top_p": 0.95, "top_k": 64, "seed": uint64(1) << 63, "seed_source": "fresh", "max_tokens": 8192}
		m["output"] = map[string]any{
			"content": "secret answer", "reasoning": "secret reasoning", "finish_reason": "tool_calls",
			"tool_calls": []any{
				map[string]any{"name": "read_file", "arguments": map[string]any{"path": "a.rs"}},
				map[string]any{"name": "run", "arguments": nil, "arguments_raw": "{\"name\":\"run\",\"args\":"},
			},
			"token_ids": []any{200005, 12, 7},
		}
		b, _ := json.Marshal(m)
		return string(b) + "\n"
	}
	ex := reuse("exact", 100, 100, 20, 3, true)
	rows := []rec{{at: 1, card: "sb-a", prompt: 120}, {at: 2, card: "sb-a", prompt: 140, reuse: ex}, {at: 3, card: "sb-b", status: 499}}
	var mixed strings.Builder
	for i, r := range rows {
		if i%2 == 0 {
			mixed.WriteString(v2(r))
		} else {
			mixed.WriteString(r.line())
		}
	}
	got, want := run(t, Filter{}, mixed.String()), run(t, Filter{}, lines(rows...))
	if got.Input.Malformed != 0 {
		t.Fatalf("v2 rows read as malformed: %+v", got.Input)
	}
	gb, _ := json.Marshal(got)
	wb, _ := json.Marshal(want)
	if !bytes.Equal(gb, wb) {
		t.Fatalf("v2 report differs from v1:\n got %s\nwant %s", gb, wb)
	}
	if bytes.Contains(gb, []byte("secret")) {
		t.Fatalf("report carries generated text: %s", gb)
	}
}
