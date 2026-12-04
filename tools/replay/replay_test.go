package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func memResponse(status int, contentType, body string, headers map[string]string) *http.Response {
	hdr := make(http.Header)
	if contentType != "" {
		hdr.Set("Content-Type", contentType)
	}
	for k, v := range headers {
		hdr.Set(k, v)
	}
	return &http.Response{
		StatusCode: status,
		Header:     hdr,
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

type fakeClock struct {
	mu      sync.Mutex
	now     time.Time
	sleeps  []time.Duration
	stepPer time.Duration
}

func newFakeClock(start time.Time) *fakeClock {
	return &fakeClock{now: start, stepPer: 10 * time.Millisecond}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(c.stepPer)
	return c.now
}

func (c *fakeClock) Sleep(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.sleeps = append(c.sleeps, d)
	c.now = c.now.Add(d)
}

func (c *fakeClock) Sleeps() []time.Duration {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]time.Duration, len(c.sleeps))
	copy(out, c.sleeps)
	return out
}

func localTempDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp(".", ".tmp-replay-test-*")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

func TestLoadReplaySet_GroupsAndOrdersMultiTurnCards(t *testing.T) {
	cards, err := LoadReplaySet(filepath.Join("testdata", "sample_cards.jsonl"))
	if err != nil {
		t.Fatalf("LoadReplaySet sample_cards.jsonl: %v", err)
	}
	if len(cards) != 4 {
		t.Fatalf("got %d cards, want 4", len(cards))
	}
	if cards[0].ID != "card-fix-1" || len(cards[0].Turns) != 3 {
		t.Fatalf("unexpected card[0]: %+v", cards[0])
	}
	for i, turn := range cards[0].Turns {
		if turn.TurnIndex != uint64(i) {
			t.Fatalf("card-fix-1 turn %d has turn_index=%d", i, turn.TurnIndex)
		}
	}

	// Directory loading with out-of-order lines and a 400 entry that should be skipped.
	dir := localTempDir(t)
	lineA1 := `{"schema_version":1,"recorded_at_ms":2000,"card_id":"c-multi","turn_index":1,"endpoint":"/v1/chat/completions","request":{"messages":[{"role":"user","content":"t1"}],"stream":false},"response":{"prompt_tokens":10,"completion_tokens":5,"ttft_ms":1,"total_ms":2,"finish_reason":"stop","status_code":200}}`
	lineA0 := `{"schema_version":1,"recorded_at_ms":1000,"card_id":"c-multi","turn_index":0,"endpoint":"/v1/chat/completions","request":{"messages":[{"role":"user","content":"t0"}],"stream":false},"response":{"prompt_tokens":5,"completion_tokens":5,"ttft_ms":1,"total_ms":2,"finish_reason":"stop","status_code":200}}`
	lineBad := `{"schema_version":1,"recorded_at_ms":1500,"card_id":"c-bad","turn_index":0,"endpoint":"/v1/chat/completions","request":{"messages":[]},"response":{"prompt_tokens":0,"completion_tokens":0,"ttft_ms":0,"total_ms":1,"finish_reason":"invalid_request","status_code":400}}`
	if err := os.WriteFile(filepath.Join(dir, "cards-20261124.jsonl"), []byte(lineA1+"\n"+lineBad+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cards-20261124.jsonl.1"), []byte(lineA0+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	dirCards, err := LoadReplaySet(dir)
	if err != nil {
		t.Fatalf("LoadReplaySet dir: %v", err)
	}
	if len(dirCards) != 1 || dirCards[0].ID != "c-multi" || len(dirCards[0].Turns) != 2 {
		t.Fatalf("unexpected dirCards: %+v", dirCards)
	}
	if dirCards[0].Turns[0].TurnIndex != 0 || dirCards[0].Turns[1].TurnIndex != 1 {
		t.Fatalf("turns not sorted: %+v", dirCards[0].Turns)
	}
}

func TestLoadReplaySetKeepsGenerationAndDeliveryOutcomes(t *testing.T) {
	const rows = `{"schema_version":1,"card_id":"sample","turn_index":0,"request":{"messages":[]},"response":{"finish_reason":"stop","status_code":200}}
{"schema_version":1,"card_id":"sample","turn_index":1,"request":{"messages":[]},"response":{"finish_reason":"cancelled","status_code":499,"generation_finish_reason":"end_turn","delivery_status":"failed"}}
{"schema_version":1,"card_id":"sample","turn_index":2,"request":{"messages":[]},"response":{"finish_reason":"length","status_code":200,"generation_finish_reason":"length","delivery_status":"written"}}`
	path := filepath.Join(t.TempDir(), "cards.jsonl")
	if err := os.WriteFile(path, []byte(rows), 0o600); err != nil {
		t.Fatal(err)
	}
	cards, err := LoadReplaySet(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(cards) != 1 || len(cards[0].Turns) != 3 {
		t.Fatalf("unexpected replay set: %+v", cards)
	}
	want := []ResponseMetrics{
		{StatusCode: 200, FinishReason: "stop"},
		{StatusCode: 499, FinishReason: "cancelled", GenerationFinishReason: "end_turn", DeliveryStatus: "failed"},
		{StatusCode: 200, FinishReason: "length", GenerationFinishReason: "length", DeliveryStatus: "written"},
	}
	for i, turn := range cards[0].Turns {
		if turn.Response != want[i] {
			t.Errorf("turn %d: got %+v, want %+v", i, turn.Response, want[i])
		}
	}
}

// Schema v2 rows add output, sampling and adapter_id; replay loads them, mixed with v1 rows, exactly as v1.
func TestLoadReplaySetAcceptsSchemaV2Rows(t *testing.T) {
	const rows = `{"schema_version":1,"recorded_at_ms":1000,"card_id":"mixed","turn_index":0,"endpoint":"/v1/chat/completions","request":{"messages":[{"role":"user","content":"t0"}]},"response":{"prompt_tokens":5,"completion_tokens":5,"ttft_ms":1,"total_ms":2,"finish_reason":"stop","status_code":200}}
{"schema_version":2,"recorded_at_ms":2000,"card_id":"mixed","turn_index":1,"endpoint":"/v1/chat/completions","request":{"messages":[{"role":"user","content":"t1"}]},"response":{"prompt_tokens":9,"completion_tokens":6,"ttft_ms":1,"total_ms":2,"finish_reason":"tool_calls","status_code":200,"generation_finish_reason":"tool_calls","delivery_status":"written"},"adapter_id":null,"sampling":{"temperature":0.7,"top_p":0.95,"top_k":64,"seed":18446744073709551615,"seed_source":"fresh","max_tokens":8192},"output":{"content":"","reasoning":"read it first","tool_calls":[{"name":"read_file","arguments":{"path":"a.rs"}},{"name":"run","arguments":null,"arguments_raw":"{\"name\":\"run\",\"args\":"}],"finish_reason":"tool_calls","token_ids":[200005,12,7]}}`
	path := filepath.Join(t.TempDir(), "cards.jsonl")
	if err := os.WriteFile(path, []byte(rows), 0o600); err != nil {
		t.Fatal(err)
	}
	cards, err := LoadReplaySet(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(cards) != 1 || len(cards[0].Turns) != 2 {
		t.Fatalf("unexpected replay set: %+v", cards)
	}
	v2 := cards[0].Turns[1]
	if v2.SchemaVersion != 2 || v2.TurnIndex != 1 || v2.Response.FinishReason != "tool_calls" || v2.Response.DeliveryStatus != "written" {
		t.Fatalf("v2 turn read wrong: %+v", v2)
	}
	if !strings.Contains(string(v2.Request), `"t1"`) {
		t.Fatalf("v2 request not kept: %s", v2.Request)
	}
}

func TestParseRetryAfter(t *testing.T) {
	now := time.Date(2026, 11, 24, 18, 0, 0, 0, time.UTC)
	if d, ok := ParseRetryAfter("5", now); !ok || d != 5*time.Second {
		t.Fatalf("got (%v, %v), want (5s, true)", d, ok)
	}
	if d, ok := ParseRetryAfter("999", now); !ok || d != 60*time.Second {
		t.Fatalf("expected clamp to 60s, got (%v, %v)", d, ok)
	}
	httpDate := now.Add(3 * time.Second).Format(http.TimeFormat)
	if d, ok := ParseRetryAfter(httpDate, now); !ok || d != 3*time.Second {
		t.Fatalf("HTTP date: got (%v, %v), want (3s, true)", d, ok)
	}
	if _, ok := ParseRetryAfter("garbage", now); ok {
		t.Fatal("expected false for invalid Retry-After")
	}
}

func TestPickKnee(t *testing.T) {
	t.Run("saturation curve picks knee below 5 percent per doubling", func(t *testing.T) {
		rungs := []RungMetrics{
			{Lanes: 8, TotalTokS: 320, PerLaneTokS: 40, TTFTP95Ms: 40, CardsCompleted: 16, CardsPerHour: 100},
			{Lanes: 16, TotalTokS: 600, PerLaneTokS: 37.5, TTFTP95Ms: 55, CardsCompleted: 32, CardsPerHour: 185},
			{Lanes: 32, TotalTokS: 960, PerLaneTokS: 30, TTFTP95Ms: 80, CardsCompleted: 64, CardsPerHour: 295},
			{Lanes: 48, TotalTokS: 1120, PerLaneTokS: 23.3, TTFTP95Ms: 110, CardsCompleted: 96, CardsPerHour: 345},
			{Lanes: 64, TotalTokS: 1210, PerLaneTokS: 18.9, TTFTP95Ms: 140, CardsCompleted: 128, CardsPerHour: 375},
			{Lanes: 96, TotalTokS: 1220, PerLaneTokS: 12.7, TTFTP95Ms: 260, CardsCompleted: 128, CardsPerHour: 378},
			{Lanes: 128, TotalTokS: 1180, PerLaneTokS: 9.2, TTFTP95Ms: 480, CardsCompleted: 128, CardsPerHour: 360},
		}
		res, err := PickKnee(rungs, DefaultKneeConfig())
		if err != nil {
			t.Fatal(err)
		}
		if res.RecommendedLanes != 64 {
			t.Fatalf("got %d lanes (%s), want 64", res.RecommendedLanes, res.Reason)
		}
	})

	t.Run("p95 TTFT ceiling and per-lane floor stop earlier", func(t *testing.T) {
		rungs := []RungMetrics{
			{Lanes: 8, TotalTokS: 320, PerLaneTokS: 40, TTFTSamples: 1, TTFTP95Ms: 50, CardsCompleted: 8, CardsPerHour: 100},
			{Lanes: 16, TotalTokS: 600, PerLaneTokS: 37.5, TTFTSamples: 1, TTFTP95Ms: 90, CardsCompleted: 16, CardsPerHour: 190},
			{Lanes: 32, TotalTokS: 1000, PerLaneTokS: 31.25, TTFTSamples: 1, TTFTP95Ms: 250, CardsCompleted: 32, CardsPerHour: 320},
		}
		res, err := PickKnee(rungs, KneeConfig{MinMarginalGain: 0.05, MaxTTFTP95Ms: 200})
		if err != nil {
			t.Fatal(err)
		}
		if res.RecommendedLanes != 16 {
			t.Fatalf("TTFT ceiling: got %d, want 16 (%s)", res.RecommendedLanes, res.Reason)
		}

		res2, err := PickKnee(rungs, KneeConfig{MinMarginalGain: 0.05, MinPerLaneTokS: 35})
		if err != nil {
			t.Fatal(err)
		}
		if res2.RecommendedLanes != 16 {
			t.Fatalf("per-lane floor: got %d, want 16 (%s)", res2.RecommendedLanes, res2.Reason)
		}
	})

	t.Run("errors halt scaling", func(t *testing.T) {
		rungs := []RungMetrics{
			{Lanes: 8, TotalTokS: 300, PerLaneTokS: 37.5, CardsCompleted: 8, CardsPerHour: 100, Errors: 0},
			{Lanes: 16, TotalTokS: 500, PerLaneTokS: 31.2, CardsCompleted: 15, CardsPerHour: 170, Errors: 1},
		}
		res, err := PickKnee(rungs, DefaultKneeConfig())
		if err != nil {
			t.Fatal(err)
		}
		if res.RecommendedLanes != 8 {
			t.Fatalf("got %d, want 8", res.RecommendedLanes)
		}
	})

	t.Run("empty or zero completed returns error", func(t *testing.T) {
		if _, err := PickKnee(nil, DefaultKneeConfig()); err == nil {
			t.Fatal("expected error for empty rungs")
		}
		if _, err := PickKnee([]RungMetrics{{Lanes: 8, Errors: 4}}, DefaultKneeConfig()); err == nil {
			t.Fatal("expected error for zero completed cards")
		}
	})
}

func TestRunSweep_InMemoryMultiTurnAndHealthAnd429Retry(t *testing.T) {
	cards, err := LoadReplaySet(filepath.Join("testdata", "sample_cards.jsonl"))
	if err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	turnSeqByCard := make(map[string][]int)
	var reqCount atomic.Int64
	var healthPolls atomic.Int64
	var sawAuth atomic.Bool

	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path == "/health" {
			healthPolls.Add(1)
			return memResponse(
				http.StatusOK,
				"application/json",
				`{"ok":true,"active_lanes":4,"inflight":5,"model_bytes":1000000,"per_lane_worst_case_bytes":250000}`,
				nil,
			), nil
		}
		if r.Header.Get("Authorization") == "Bearer secret-replay-token" {
			sawAuth.Store(true)
		}
		n := reqCount.Add(1)
		// Inject deterministic 429 + Retry-After on the 2nd request.
		if n == 2 {
			return memResponse(
				http.StatusTooManyRequests,
				"application/json",
				`{"error":{"message":"busy"}}`,
				map[string]string{"Retry-After": "2"},
			), nil
		}

		var body struct {
			Stream   bool              `json:"stream"`
			Messages []json.RawMessage `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			return memResponse(http.StatusBadRequest, "application/json", `{"error":{"message":"bad json"}}`, nil), nil
		}
		cardID := r.Header.Get("X-Inky-Card-Id")
		mu.Lock()
		turnSeqByCard[cardID] = append(turnSeqByCard[cardID], len(body.Messages))
		mu.Unlock()

		if body.Stream {
			sse := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":16}}\n\n" +
				"data: [DONE]\n\n"
			return memResponse(http.StatusOK, "text/event-stream", sse, nil), nil
		}
		return memResponse(
			http.StatusOK,
			"application/json",
			`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":12}}`,
			nil,
		), nil
	})

	clk := newFakeClock(time.Date(2026, 11, 24, 18, 0, 0, 0, time.UTC))
	cfg := SweepConfig{
		BaseURL:        "http://inky.invalid:8090",
		APIKey:         "secret-replay-token",
		LaneCounts:     []int{2, 4},
		CardsPerRung:   4,
		MaxRetries:     4,
		HealthInterval: 50 * time.Millisecond,
		Knee:           DefaultKneeConfig(),
		Client:         &http.Client{Transport: transport},
		Clock:          clk,
	}

	rungs, knee, err := RunSweep(context.Background(), cfg, cards)
	if err != nil {
		t.Fatalf("RunSweep: %v", err)
	}
	if len(rungs) != 2 {
		t.Fatalf("got %d rungs, want 2", len(rungs))
	}
	if !sawAuth.Load() {
		t.Fatal("expected Authorization bearer header to be sent")
	}
	if healthPolls.Load() < 4 {
		t.Fatalf("expected initial, periodic, and final /health polls without real tickers, got %d", healthPolls.Load())
	}
	if rungs[0].Retries429 != 1 {
		t.Fatalf("rung 0 retries_429=%d, want 1", rungs[0].Retries429)
	}
	sleeps := clk.Sleeps()
	if len(sleeps) != 1 || sleeps[0] != 2*time.Second {
		t.Fatalf("expected single 2s Retry-After sleep on fakeClock, got %v", sleeps)
	}

	for _, r := range rungs {
		if r.CardsCompleted != 4 || r.Errors != 0 {
			t.Fatalf("unexpected rung %+v", r)
		}
		if r.TotalTokS <= 0 || r.PerLaneTokS <= 0 || r.CardsPerHour <= 0 {
			t.Fatalf("expected positive rates in %+v", r)
		}
		// 1_000_000 + 4 * 250_000 = 2_000_000
		if r.PeakBudgetEstimateBytes != 2_000_000 || r.PeakMemoryBytes != 0 {
			t.Fatalf("budget-only health promoted to measured memory or estimated incorrectly: %+v", r)
		}
		if r.TTFTSamples != 7 {
			t.Fatalf("expected only the seven streaming turns to contribute to TTFT: %+v", r)
		}
	}

	// Verify multi-turn cards executed turns in strictly increasing message-count order.
	mu.Lock()
	for cid, lens := range turnSeqByCard {
		for i := 1; i < len(lens); i++ {
			if lens[i] <= lens[i-1] {
				t.Fatalf("card %s turns executed out of order: message counts %v", cid, lens)
			}
		}
	}
	mu.Unlock()

	md := FormatMarkdown(rungs, knee)
	if strings.Contains(md, "secret-replay-token") {
		t.Fatal("API key must never appear in Markdown output")
	}
	if !strings.Contains(md, "Recommended default lane count:") {
		t.Fatalf("missing recommendation in markdown:\n%s", md)
	}
	tsv := FormatTSV(rungs)
	if !strings.HasPrefix(tsv, "lanes\ttotal_tok_s\t") {
		t.Fatalf("unexpected TSV header:\n%s", tsv)
	}
}

func TestRunCLI_MarkdownAndTSVOutputs(t *testing.T) {
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path == "/health" {
			return memResponse(http.StatusOK, "application/json", `{"ok":true,"active_lanes":2,"inflight":2,"peak_memory_bytes":4096}`, nil), nil
		}
		var body struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if body.Stream {
			sse := "data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":8}}\n\ndata: [DONE]\n\n"
			return memResponse(http.StatusOK, "text/event-stream", sse, nil), nil
		}
		return memResponse(http.StatusOK, "application/json", `{"choices":[{"message":{"role":"assistant","content":"x"},"finish_reason":"stop"}],"usage":{"completion_tokens":8}}`, nil), nil
	})

	dir := localTempDir(t)
	outMD := filepath.Join(dir, "summary.md")
	outTSV := filepath.Join(dir, "summary.tsv")
	var stdout, stderr bytes.Buffer
	clk := newFakeClock(time.Date(2026, 11, 24, 18, 0, 0, 0, time.UTC))

	code := runCLIWithDeps(
		[]string{
			"--url", "http://inky.invalid:8090",
			"--input", filepath.Join("testdata", "sample_cards.jsonl"),
			"--lanes", "2,4",
			"--cards", "4",
			"--out-md", outMD,
			"--out-tsv", outTSV,
		},
		func(string) string { return "" },
		&http.Client{Transport: transport},
		clk,
		&stdout,
		&stderr,
	)
	if code != 0 {
		t.Fatalf("runCLI exited %d, stderr=%s", code, stderr.String())
	}
	mdBytes, err := os.ReadFile(outMD)
	if err != nil {
		t.Fatal(err)
	}
	tsvBytes, err := os.ReadFile(outTSV)
	if err != nil {
		t.Fatal(err)
	}
	if string(mdBytes) != stdout.String() {
		t.Fatalf("written markdown does not match stdout")
	}
	if !strings.Contains(string(tsvBytes), "\n2\t") || !strings.Contains(string(tsvBytes), "\n4\t") {
		t.Fatalf("missing lane rows in TSV:\n%s", tsvBytes)
	}
}

func TestReplayMissingIDsAndLegacyRestarts(t *testing.T) {
	dir := localTempDir(t)
	for i, name := range []string{"cards.jsonl", "cards.jsonl.1"} {
		data := fmt.Sprintf(`{"request":{}, "recorded_at_ms":%d}
{"card_id":"card-1", "turn_index":0, "request":{}, "recorded_at_ms":%d}
`, i+1, i+1)
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	cards, err := LoadReplaySet(dir)
	if err != nil || len(cards) != 4 {
		t.Fatalf("cards = %+v, err = %v", cards, err)
	}
	for _, card := range cards {
		if len(card.Turns) != 1 {
			t.Fatalf("unrelated turns were grouped as one card: %+v", card)
		}
	}
}

func TestKneeCannotCrossFailedRung(t *testing.T) {
	rungs := []RungMetrics{
		{Lanes: 32, CardsCompleted: 32, TotalTokS: 300},
		{Lanes: 8, CardsCompleted: 8, TotalTokS: 100},
		{Lanes: 16, Errors: 16},
	}
	res, err := PickKnee(rungs, DefaultKneeConfig())
	if err != nil || res.RecommendedLanes != 8 || !strings.Contains(res.Reason, "16 lanes") {
		t.Fatalf("failed rung was skipped: %+v, %v", res, err)
	}
	for _, cfg := range []KneeConfig{{MinPerLaneTokS: 1}, {MaxTTFTP95Ms: 1000}} {
		if res, err := PickKnee(rungs, cfg); err == nil || res.RecommendedLanes != 0 {
			t.Fatalf("no rung satisfies the limits: %+v, %v", res, err)
		}
	}
}

func TestNegativeDurationRejectedBeforeTraffic(t *testing.T) {
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(500)
	}))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	cfg := SweepConfig{BaseURL: srv.URL, Duration: -time.Second, CardsPerRung: 1, LaneCounts: []int{1}}
	if _, _, err := RunSweep(ctx, cfg, []Card{{ID: "sample"}}); err == nil || !strings.Contains(err.Error(), "duration") || calls.Load() != 0 {
		t.Fatalf("err = %v, requests = %d", err, calls.Load())
	}
	var out, stderr bytes.Buffer
	code := runCLI([]string{"--input", "testdata/sample_cards.jsonl", "--duration=-1s", "--url", srv.URL}, os.Getenv, &out, &stderr)
	if code != 2 || !strings.Contains(stderr.String(), "--duration") || calls.Load() != 0 {
		t.Fatalf("exit = %d, requests = %d, stderr = %s", code, calls.Load(), stderr.String())
	}
}

func TestMemorySamplePeaksAndUnavailableOutput(t *testing.T) {
	var samples memorySamples
	samples.observe(healthTelemetry{ProcessFootprintBytes: 360, ActiveLanes: 1, ModelBytes: 100, PerLaneWorstCaseBytes: 100})
	samples.observe(healthTelemetry{ProcessFootprintBytes: 220, ActiveLanes: 4, ModelBytes: 100, PerLaneWorstCaseBytes: 100})
	if samples.observed != 360 || samples.budget != 500 {
		t.Fatalf("unexpected independent peaks: observed=%d budget=%d", samples.observed, samples.budget)
	}
	rungs := []RungMetrics{{Lanes: 1, PeakBudgetEstimateBytes: 500, CardsCompleted: 1}}
	tsv := strings.Split(strings.TrimSpace(FormatTSV(rungs)), "\n")
	head, row := strings.Split(tsv[0], "\t"), strings.Split(tsv[1], "\t")
	values := map[string]string{}
	for i, name := range head {
		values[name] = row[i]
	}
	for field, want := range map[string]string{
		"ttft_samples":               "0",
		"turn_samples":               "0",
		"turn_p50_ms":                "n/a",
		"ttft_p95_ms":                "n/a",
		"ttft_p50_ms":                "n/a",
		"peak_memory_bytes":          "n/a",
		"peak_budget_estimate_bytes": "500",
		"peak_rss_bytes":             "n/a",
		"min_headroom_bytes":         "n/a",
		"host_memory_bytes":          "n/a",
	} {
		if values[field] != want {
			t.Fatalf("%s = %q, want %q", field, values[field], want)
		}
	}
}

func TestCLIReportsRungWhenRequestedTTFTIsUnavailable(t *testing.T) {
	dir := localTempDir(t)
	input := filepath.Join(dir, "recording.jsonl")
	if err := os.WriteFile(input, []byte(`{"request":{"stream":false},"card_id":"buffered"}`+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"ok":true,"process_footprint_bytes":321}`)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}`)
	}))
	defer srv.Close()
	var out, stderr bytes.Buffer
	tsvPath := filepath.Join(dir, "summary.tsv")
	code := runCLI([]string{"--input", input, "--url", srv.URL, "--lanes", "1", "--max-ttft-p95-ms", "1000", "--out-tsv", tsvPath}, os.Getenv, &out, &stderr)
	if code != 1 || !strings.Contains(stderr.String(), "no streaming TTFT samples") || strings.Contains(out.String(), "Recommended default") {
		t.Fatalf("exit=%d, stderr=%s, report=%s", code, stderr.String(), out.String())
	}
	tsv, err := os.ReadFile(tsvPath)
	if err != nil || !strings.Contains(string(tsv), "\tn/a\tn/a\t321\t1\t") {
		t.Fatalf("rung measurements missing: %q, %v", tsv, err)
	}
}

func TestLoadReplaySetReadsLargeRecorderRowAndFollowingTurn(t *testing.T) {
	path := filepath.Join(localTempDir(t), "cards.jsonl")
	first := `{"card_id":"large","turn_index":0,"request":{"metadata":"` + strings.Repeat("x", 16<<20) + `"}}`
	second := `{"card_id":"large","turn_index":1,"request":{"stream":true}}`
	if err := os.WriteFile(path, []byte(first+"\n"+second), 0o600); err != nil {
		t.Fatal(err)
	}
	cards, err := LoadReplaySet(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(cards) != 1 || len(cards[0].Turns) != 2 {
		t.Fatalf("expected one two-turn card, got %d cards", len(cards))
	}
	turns := cards[0].Turns
	if len(turns[0].Request) != len(`{"metadata":""}`)+(16<<20) || string(turns[1].Request) != `{"stream":true}` {
		t.Fatal("the loader lost part of the large request or its following turn")
	}
}

func TestParseMemoryTelemetryParsers(t *testing.T) {
	rss, err := ParsePSRssKiB("  2048 \n")
	if err != nil || rss != 2048*1024 {
		t.Fatalf("ParsePSRssKiB = (%d, %v), want %d", rss, err, 2048*1024)
	}
	for _, bad := range []string{"", "0", "-5", "abc", "12 34"} {
		if _, err := ParsePSRssKiB(bad); err == nil {
			t.Fatalf("ParsePSRssKiB(%q) unexpectedly succeeded", bad)
		}
	}

	memsize, err := ParseSysctlMemsize("68719476736\n")
	if err != nil || memsize != 68719476736 {
		t.Fatalf("ParseSysctlMemsize = (%d, %v)", memsize, err)
	}
	for _, bad := range []string{"", "0", "-1", "notanumber"} {
		if _, err := ParseSysctlMemsize(bad); err == nil {
			t.Fatalf("ParseSysctlMemsize(%q) unexpectedly succeeded", bad)
		}
	}

	const sampleVMStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    90000.
Pages active:                                 400000.
Pages inactive:                               900000.
Pages speculative:                              1000.
Pages wired down:                             150000.
Pages purgeable:                                9000.
`
	freeB, availB, err := ParseVMStat(sampleVMStat)
	if err != nil {
		t.Fatalf("ParseVMStat: %v", err)
	}
	if wantFree := uint64(91000) * 16384; freeB != wantFree {
		t.Fatalf("freeB = %d, want %d", freeB, wantFree)
	}
	if wantAvail := uint64(1000000) * 16384; availB != wantAvail {
		t.Fatalf("availB = %d, want %d", availB, wantAvail)
	}
	if _, _, err := ParseVMStat("Pages free: 10.\n"); err == nil {
		t.Fatal("expected ParseVMStat to fail without page size header")
	}
	if _, _, err := ParseVMStat("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages active: 10.\n"); err == nil {
		t.Fatal("expected ParseVMStat to fail without Pages free")
	}

	meminfo, err := ParseProcMeminfo("MemTotal:       16384000 kB\nMemFree:         2000000 kB\nMemAvailable:   10240000 kB\n")
	if err != nil || meminfo.TotalBytes != 16384000*1024 || meminfo.AvailableBytes != 10240000*1024 || meminfo.FreeBytes != 2000000*1024 {
		t.Fatalf("ParseProcMeminfo = %+v, err=%v", meminfo, err)
	}
	fallback, err := ParseProcMeminfo("MemTotal: 4096 kB\nMemFree: 512 kB\nBuffers: 256 kB\nCached: 1024 kB\n")
	if err != nil || fallback.AvailableBytes != (512+256+1024)*1024 {
		t.Fatalf("ParseProcMeminfo fallback = %+v, err=%v", fallback, err)
	}
}

func TestRunSweepTracksInjectedRSSMinHeadroomAndForceStream(t *testing.T) {
	cards, err := LoadReplaySet(filepath.Join("testdata", "sample_cards.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path == "/health" {
			return memResponse(http.StatusOK, "application/json", `{"ok":true,"active_lanes":2,"process_footprint_bytes":5000,"model_bytes":1000,"per_lane_worst_case_bytes":500}`, nil), nil
		}
		var body struct {
			Stream bool `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			return memResponse(http.StatusBadRequest, "application/json", `{"error":{"message":"bad json"}}`, nil), nil
		}
		if !body.Stream {
			return memResponse(http.StatusBadRequest, "application/json", `{"error":{"message":"expected force-stream"}}`, nil), nil
		}
		sse := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":5}}\n\ndata: [DONE]\n\n"
		return memResponse(http.StatusOK, "text/event-stream", sse, nil), nil
	})

	rssReadings := []uint64{1000, 4200, 2900}
	headroomReadings := []uint64{8000, 3500, 6200}
	var pollIdx atomic.Int64

	cfg := SweepConfig{
		BaseURL:        "http://inky.invalid:8090",
		LaneCounts:     []int{2},
		CardsPerRung:   4,
		HealthInterval: 5 * time.Millisecond,
		ServerPID:      4242,
		ForceStream:    true,
		RSSSampler: func(pid int) (uint64, error) {
			if pid != 4242 {
				return 0, fmt.Errorf("unexpected pid %d", pid)
			}
			i := int(pollIdx.Load()) % len(rssReadings)
			return rssReadings[i], nil
		},
		HeadroomSampler: func() (SystemMemorySample, error) {
			i := int(pollIdx.Add(1)-1) % len(headroomReadings)
			return SystemMemorySample{
				TotalBytes:     16000,
				AvailableBytes: headroomReadings[i],
				FreeBytes:      headroomReadings[i] / 2,
			}, nil
		},
		Client: &http.Client{Transport: transport},
		Clock:  newFakeClock(time.Date(2026, 11, 25, 18, 0, 0, 0, time.UTC)),
	}

	rungs, _, err := RunSweep(context.Background(), cfg, cards)
	if err != nil {
		t.Fatalf("RunSweep: %v", err)
	}
	if len(rungs) != 1 {
		t.Fatalf("got %d rungs, want 1", len(rungs))
	}
	r := rungs[0]
	// sample_cards.jsonl has 9 turns across 4 cards (7 streamed + 2 buffered); ForceStream streams all 9.
	if r.TTFTSamples != 9 {
		t.Fatalf("TTFTSamples = %d, want 9 with ForceStream", r.TTFTSamples)
	}
	if r.PeakMemoryBytes != 5000 || r.PeakBudgetEstimateBytes != 2000 {
		t.Fatalf("footprint=%d budget=%d", r.PeakMemoryBytes, r.PeakBudgetEstimateBytes)
	}
	if r.PeakRSSBytes != 4200 || r.RSSSamples < 3 {
		t.Fatalf("PeakRSSBytes=%d RSSSamples=%d, want 4200 and >=3", r.PeakRSSBytes, r.RSSSamples)
	}
	if r.MinHeadroomBytes != 3500 || r.HostMemoryBytes != 16000 || r.HeadroomSamples < 3 {
		t.Fatalf("MinHeadroomBytes=%d HostMemoryBytes=%d HeadroomSamples=%d", r.MinHeadroomBytes, r.HostMemoryBytes, r.HeadroomSamples)
	}
	tsv := FormatTSV(rungs)
	if !strings.Contains(tsv, "\t4200\t3500\t16000\t") {
		t.Fatalf("unexpected RSS/headroom columns in TSV:\n%s", tsv)
	}
}

func TestNegativeServerPIDRejectedBeforeTraffic(t *testing.T) {
	var calls atomic.Int64
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls.Add(1)
		return memResponse(http.StatusInternalServerError, "application/json", `{}`, nil), nil
	})
	var out, stderr bytes.Buffer
	code := runCLIWithDeps(
		[]string{"--input", filepath.Join("testdata", "sample_cards.jsonl"), "--server-pid=-1", "--url", "http://inky.invalid:8090"},
		func(string) string { return "" },
		&http.Client{Transport: transport},
		newFakeClock(time.Date(2026, 11, 25, 18, 0, 0, 0, time.UTC)),
		&out,
		&stderr,
	)
	if code != 2 || !strings.Contains(stderr.String(), "--server-pid") || calls.Load() != 0 {
		t.Fatalf("exit=%d requests=%d stderr=%s", code, calls.Load(), stderr.String())
	}
}

func TestRunRungTurnRateAndLatencyIncludeRetries(t *testing.T) {
	clk := &fakeClock{now: time.Unix(0, 0)}
	step := 0
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path == "/health" {
			clk.Sleep(5 * time.Second)
			return memResponse(200, "application/json", `{"ok":true}`, nil), nil
		}
		step++
		switch step {
		case 1:
			clk.Sleep(100 * time.Millisecond)
			return memResponse(429, "application/json", "{}", map[string]string{"Retry-After": "1"}), nil
		case 3:
			clk.Sleep(300 * time.Millisecond)
			return memResponse(500, "application/json", "{}", nil), nil
		}
		clk.Sleep(200 * time.Millisecond)
		return memResponse(200, "application/json", `{"choices":[{"message":{"role":"assistant"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}`, nil), nil
	})
	turn := RecordedEntry{Endpoint: "/v1/chat/completions", Request: json.RawMessage(`{}`)}
	cards := []Card{{ID: "partial", Turns: []RecordedEntry{turn, turn}}, {ID: "singleton", Turns: []RecordedEntry{turn}}}
	cfg := SweepConfig{Clock: clk, Client: &http.Client{Transport: transport}, BaseURL: "http://replay.invalid", HealthInterval: time.Hour, MaxRetries: 1}
	rung := RunRung(context.Background(), cfg, 1, cards)
	rows := strings.Split(strings.TrimSpace(FormatTSV([]RungMetrics{rung})), "\n")
	fields := strings.Split(rows[0], "\t")
	values := strings.Split(rows[1], "\t")
	metrics := map[string]string{}
	for i, k := range fields {
		metrics[k] = values[i]
	}
	// A 1.3s retried turn and a 0.2s singleton succeed. The 0.3s failure
	// contributes to wall time, but supplies no successful latency sample.
	// Legacy card/token rates also count the final 5s health sample (6.8s total).
	for key, want := range map[string]string{
		"cards_completed": "1", "errors": "1", "retries_429": "1", "ttft_p50_ms": "n/a",
		"cards_per_hour": "529.4", "total_tok_s": "0.29", "per_lane_tok_s": "0.29",
		"turns_completed": "2", "elapsed_seconds": "1.800000", "turns_per_hour": "4000.0",
		"turn_p50_ms": "750.0", "turn_samples": "2",
	} {
		if got := metrics[key]; got != want {
			t.Errorf("%s = %q, want %q", key, got, want)
		}
	}
}

func TestReplayHTTPClientHasNoOverallTimeout(t *testing.T) {
	for _, lanes := range []int{1, 24, 64} {
		if got := replayHTTPClient(lanes).Timeout; got != 0 {
			t.Fatalf("replayHTTPClient(%d).Timeout = %v, want 0: a client deadline cancels slow server turns and ends runs at multiples of it", lanes, got)
		}
	}
}
