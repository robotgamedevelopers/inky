package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

// oldPrompt is the original per-stream construction (repeated prepend), kept only as a test oracle.
// It also returns the total bytes of every intermediate string the prepends produced.
func oldPrompt(i, pad int) (string, int) {
	p := fmt.Sprintf("Explain how to implement %s in %s, with code, then list its failure modes.", topics[i%len(topics)], langs[(i/len(topics))%len(langs)])
	built := 0
	for k := 0; k < pad; k++ {
		p = fmt.Sprintf("Background note %d-%d: the system under discussion handles requests in a loop, validates each input, and logs every refusal with its reason.\n", i, k) + p
		built += len(p)
	}
	return p, built
}

func oldBody(i, predict, pad int) []byte {
	p, _ := oldPrompt(i, pad)
	b, err := json.Marshal(map[string]any{"model": "inky", "max_tokens": predict, "temperature": 0.7, "reasoning_effort": "none",
		"messages": []map[string]string{{"role": "user", "content": p}}})
	if err != nil {
		panic(err)
	}
	return b
}

// Every body buildBodies produces is byte-identical to the old per-stream construction.
func TestBuildBodiesMatchOldConstruction(t *testing.T) {
	for _, pad := range []int{0, 1, 2, 7, 1024} {
		got := buildBodies(70, 256, pad)
		for i := range got {
			if want := oldBody(i, 256, pad); !bytes.Equal(got[i], want) {
				t.Fatalf("stream %d pad %d: body differs (len %d vs %d)", i, pad, len(got[i]), len(want))
			}
		}
	}
}

func TestOldConstructionCostAtPad1024(t *testing.T) {
	p, built := oldPrompt(0, 1024)
	t.Logf("stream 0 pad 1024: prompt %d bytes, intermediate concatenations %d bytes", len(p), built)
	if len(p) != 144382 || built != 73975471 {
		t.Fatalf("got prompt %d bytes and %d intermediate bytes, want 144382 and 73975471", len(p), built)
	}
}

func TestBuildBodiesIsPureAndComplete(t *testing.T) {
	bodies := buildBodies(5, 32, 3)
	if len(bodies) != 5 {
		t.Fatalf("got %d bodies, want 5", len(bodies))
	}
	for i, b := range bodies {
		var v struct {
			Model     string `json:"model"`
			MaxTokens int    `json:"max_tokens"`
			Messages  []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(b, &v); err != nil {
			t.Fatalf("body %d: %v", i, err)
		}
		want, _ := oldPrompt(i, 3)
		if v.Model != "inky" || v.MaxTokens != 32 || len(v.Messages) != 1 || v.Messages[0].Role != "user" || v.Messages[0].Content != want {
			t.Fatalf("body %d unexpected: %s", i, b)
		}
	}
	again := buildBodies(5, 32, 3)
	for i := range bodies {
		if !bytes.Equal(bodies[i], again[i]) {
			t.Fatalf("body %d not deterministic", i)
		}
	}
}

// runLoad must send exactly the prebuilt bodies; construction lives in buildBodies, called before the timer.
func TestRunLoadSendsPrebuiltBodies(t *testing.T) {
	want := buildBodies(4, 16, 2)
	var mu sync.Mutex
	seen := map[string]bool{}
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		b, _ := io.ReadAll(r.Body)
		_ = r.Body.Close()
		mu.Lock()
		seen[string(b)] = true
		mu.Unlock()
		return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(`{"usage":{"completion_tokens":1}}`))}, nil
	})}
	var ticks int64
	var tmu sync.Mutex
	fakeNow := func() time.Time {
		tmu.Lock()
		defer tmu.Unlock()
		ticks++
		return time.Unix(0, ticks*int64(time.Millisecond))
	}
	var stdout, stderr bytes.Buffer
	if code := runLoad([]string{"-url", "http://inky.invalid/x", "-n", "4", "-predict", "16", "-pad", "2"}, client, fakeNow, &stdout, &stderr); code != 0 {
		t.Fatalf("exit %d: %s %s", code, stdout.String(), stderr.String())
	}
	for i, b := range want {
		if !seen[string(b)] {
			t.Fatalf("body %d not sent", i)
		}
	}
}
