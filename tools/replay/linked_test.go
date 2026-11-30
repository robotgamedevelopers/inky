package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

const linkedFixture = "../../tests/replay/linked_tool_turns.jsonl"

func linkedCards(t *testing.T) []Card {
	t.Helper()
	cards, e := LoadReplaySet(linkedFixture)
	if e != nil {
		t.Fatal(e)
	}
	return cards
}
func chatToolStream(name, args string) string {
	chunk := func(choice any, usage any) string {
		row := map[string]any{"choices": []any{choice}}
		if usage != nil {
			row["usage"] = usage
		}
		b, _ := json.Marshal(row)
		return "data: " + string(b) + "\n\n"
	}
	call := map[string]any{"index": 0, "function": map[string]any{"name": name, "arguments": args}}
	return chunk(map[string]any{"delta": map[string]any{"tool_calls": []any{call}}}, nil) +
		chunk(map[string]any{"delta": map[string]any{}, "finish_reason": "tool_calls"}, map[string]any{"completion_tokens": 1, "prompt_tokens": 12, "prompt_tokens_details": map[string]int{"cached_tokens": 8}, "inky_replay": map[string]any{"cache_visible": true, "queue_ms": 2, "prefill_ms": 4}}) + "data: [DONE]\n\n"
}
func TestLinkedReplayCausalForkAnd429(t *testing.T) {
	for _, scenario := range []string{"valid", "refused", "missing call"} {
		refuse := scenario == "refused"
		cards := linkedCards(t)
		var mu sync.Mutex
		var completedParent time.Time
		children := 0
		health := 0
		client := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			body := ""
			status := 200
			if req.URL.Path == "/health" {
				mu.Lock()
				health++
				body = fmt.Sprintf(`{"spill_restore_us_total":%d,"spill_bytes_written_total":%d}`, health*500, health*4096)
				mu.Unlock()
			} else {
				raw, err := io.ReadAll(req.Body)
				if err != nil {
					return nil, err
				}
				if bytes.Contains(raw, []byte("inky_link")) || !bytes.Contains(raw, []byte(`"stream":true`)) {
					t.Error("requests must be prebuilt and stripped of linkage")
				}
				var v struct {
					Messages []struct{ Content string }
					Tools    []struct{ Function struct{ Name string } }
				}
				if err = json.Unmarshal(raw, &v); err != nil {
					return nil, err
				}
				name := v.Tools[0].Function.Name
				args := `{"path":"foo"}`
				if name == "run_cmd" {
					args = `{"cmd":"x"}`
				}
				if len(v.Messages) == 1 && name == "read_file" {
					if refuse {
						status = 429
					}
					mu.Lock()
					completedParent = time.Now()
					mu.Unlock()
				} else if len(v.Messages) > 1 {
					minimum := 18 * time.Millisecond
					if strings.Contains(string(raw), "slow branch") {
						minimum = 140 * time.Millisecond
					}
					mu.Lock()
					if completedParent.IsZero() || time.Since(completedParent) < minimum {
						t.Errorf("early child; expected >= %s", minimum)
					}
					children++
					mu.Unlock()
				}
				body = chatToolStream(name, args)
				if strings.Contains(string(raw), "slow branch") || (scenario == "missing call" && len(v.Messages) > 1) {
					body = "data: " + `{"choices":[{"delta":{"content":"finished"},"finish_reason":"stop"}],"usage":{"completion_tokens":1,"prompt_tokens":12,"prompt_tokens_details":{"cached_tokens":8},"inky_replay":{"cache_visible":true,"queue_ms":2,"prefill_ms":4}}}` + "\n\ndata: [DONE]\n\n"
				}
			}
			return &http.Response{StatusCode: status, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(body))}, nil
		})}
		var out bytes.Buffer
		e := linkedSweep(context.Background(), cards, []int{2}, "http://test", "", client, &out)
		var r linkedReport
		if err := json.Unmarshal(out.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		if refuse {
			if e == nil || r.Failed != 1 || r.HTTP429 != 1 || r.Blocked != 2 || children != 0 || r.CompletedTrajectories != 1 || r.ReturnToFirstTokenMS != nil {
				t.Fatalf("failure accounting %+v, %v", r, e)
			}
			continue
		}
		if scenario == "missing call" {
			if e == nil || r.Failed != 1 || r.Blocked != 0 || r.CompletedTrajectories != 1 || r.ReturnToValidArgsMS != nil {
				t.Fatalf("missing required child call: %+v, %v", r, e)
			}
			continue
		}
		if e != nil || r.CompletedTrajectories != 2 || children != 2 || r.ReturnToFirstTokenMS.N != 2 || r.ReturnToValidArgsMS == nil || r.ReturnToValidArgsMS.N != 1 || r.FreshTokens != 16 || r.ReusedTokens != 32 || r.QueueMS.P95 != 2 || r.PrefillMS.P50 != 4 || *r.RestoreMS != 0.5 || *r.SpillBytesWritten != 4096 {
			t.Fatalf("unexpected report %+v err=%v", r, e)
		}
	}
}
func TestLinkedArgsAndTruncatedStreams(t *testing.T) {
	turns, err := prepareLinked(linkedCards(t))
	if err != nil {
		t.Fatal(err)
	}
	turn := turns[0]
	for _, tc := range []struct {
		name, args string
		valid      bool
	}{{"read_file", `{"path":"x"}`, true}, {"read_file", `{"path":9}`, false}, {"read_file", `{}`, false}, {"read_file", `{"path":`, false}, {"undeclared", `{"path":"x"}`, false}} {
		stream := chatToolStream(tc.name, tc.args)
		m, e := readLinked(strings.NewReader(stream), turn, time.Now())
		if e != nil || m.validCall != tc.valid || (m.args != nil) != tc.valid {
			t.Fatalf("%+v %+v %v", tc, m, e)
		}
		if _, e = readLinked(strings.NewReader(strings.TrimSuffix(stream, "data: [DONE]\n\n")), turn, time.Now()); e == nil {
			t.Fatal("truncated stream accepted")
		}
	}
	turn.endpoint = "/v1/messages"
	events := []string{`{"type":"message_start","message":{"type":"message","role":"assistant"}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"read_file","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"x\"}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2,"input_tokens":3,"cache_read_input_tokens":9,"inky_replay":{"cache_visible":true,"queue_ms":1,"prefill_ms":3}}}`,
		`{"type":"message_stop"}`}
	stream := "data: " + strings.Join(events, "\n\ndata: ") + "\n\n"
	m, e := readLinked(strings.NewReader(stream), turn, time.Now())
	if e != nil || !m.validCall || m.args == nil || m.fresh != 3 || m.reused != 9 {
		t.Fatalf("Messages %+v error %v", m, e)
	}
}
func TestLinkedTwoChoicesEachCallingAtToolIndexZero(t *testing.T) {
	turns, err := prepareLinked(linkedCards(t))
	if err != nil {
		t.Fatal(err)
	}
	turn := turns[0]
	turn.chatStream = newChatStreamOptions(false, 2)
	call := func(choice int, name, args string) string {
		return fmt.Sprintf(`{"choices":[{"index":%d,"delta":{"tool_calls":[{"index":0,"function":{"name":%q,"arguments":%q}}]}}]}`, choice, name, args)
	}
	frames := []string{
		call(0, "read_file", `{"path":`),
		call(1, "read_file", `{"pa`),
		call(0, "", `"a"}`),
		call(1, "", `th":"b"}`),
		`{"choices":[{"index":1,"delta":{},"finish_reason":"tool_calls"}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"completion_tokens":4}}`,
		"[DONE]",
	}
	stream := "data: " + strings.Join(frames, "\n\ndata: ") + "\n\n"
	m, e := readLinked(strings.NewReader(stream), turn, time.Now())
	if e != nil || !m.validCall || m.invalidCall || m.args == nil {
		t.Fatalf("two valid choices: %+v %v", m, e)
	}
	// one choice with broken arguments is still caught
	broken := strings.Replace(stream, `th\":\"b\"}`, `th\":9}`, 1)
	if broken == stream {
		t.Fatal("plant not applied")
	}
	if m, e = readLinked(strings.NewReader(broken), turn, time.Now()); e != nil || !m.validCall || !m.invalidCall {
		t.Fatalf("one invalid choice: %+v %v", m, e)
	}
}
func TestLinkedRejectsBrokenLinksBeforeSending(t *testing.T) {
	for _, op := range []string{"missing", "cycle", "duplicate", "time", "legacy"} {
		cards := linkedCards(t)
		var obj map[string]any
		if err := json.Unmarshal(cards[0].Turns[0].Request, &obj); err != nil {
			t.Fatal(err)
		}
		l := obj["inky_link"].(map[string]any)
		switch op {
		case "missing":
			l["parent"] = "missing"
			l["tool_start_ms"] = 0
			l["tool_return_ms"] = 0
		case "cycle":
			l["parent"] = l["id"]
			l["tool_start_ms"] = 0
			l["tool_return_ms"] = 0
		case "duplicate":
			cards = append(cards, cards[0])
		case "time":
			l["request_ms"] = -1
		case "legacy":
			delete(obj, "inky_link")
		}
		cards[0].Turns[0].Request, _ = json.Marshal(obj)
		if _, e := prepareLinked(cards); e == nil {
			t.Errorf("%s accepted", op)
		}
	}
}
