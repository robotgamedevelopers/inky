package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v5"
)

type linkedStream struct {
	first, args, queue, prefill     *float64
	fresh, reused                   int
	usageOK, validCall, invalidCall bool
}
type toolFragments struct {
	name    string
	initial json.RawMessage
	text    strings.Builder
}

func (f *toolFragments) valid(schemas map[string]*jsonschema.Schema) bool {
	if f.name == "" || schemas[f.name] == nil {
		return false
	}
	raw := f.initial
	if f.text.Len() > 0 {
		raw = []byte(f.text.String())
	}
	if !json.Valid(raw) {
		return false
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var args map[string]any
	return decoder.Decode(&args) == nil && args != nil && schemas[f.name].Validate(args) == nil
}

type linkedUsage struct {
	Prompt    *int `json:"prompt_tokens"`
	Input     *int `json:"input_tokens"`
	CacheRead *int `json:"cache_read_input_tokens"`
	Details   struct {
		Cached *int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	Timing *struct {
		Queue   *float64 `json:"queue_ms"`
		Prefill *float64 `json:"prefill_ms"`
		Visible bool     `json:"cache_visible"`
	} `json:"inky_replay"`
}

func readLinked(reader io.Reader, t *linkedTurn, returned time.Time) (linkedStream, error) {
	var m linkedStream
	// Fragments are keyed by (choice, tool index): an n-choice chat stream
	// interleaves choices that each number their tool calls from 0.
	type callKey struct{ choice, tool int }
	calls := map[callKey]*toolFragments{}
	get := func(k callKey) *toolFragments {
		if calls[k] == nil {
			calls[k] = &toolFragments{}
		}
		return calls[k]
	}
	messages := t.endpoint == "/v1/messages"
	elapsed := func(at time.Time) *float64 { ms := at.Sub(returned).Seconds() * 1000; return &ms }
	accept := func(f *toolFragments, completed time.Time) {
		if f == nil || !f.valid(t.schemas) {
			m.invalidCall = true
			return
		}
		m.validCall = true
		if !returned.IsZero() {
			v := elapsed(completed)
			if m.args == nil || *v < *m.args {
				m.args = v
			}
		}
	}
	observe := func(data string, output bool) error {
		now := time.Now()
		if output && !returned.IsZero() && m.first == nil {
			m.first = elapsed(now)
		}
		if data == "[DONE]" {
			return nil
		}
		var e struct {
			Type  string
			Index int
			Block struct {
				Type, Name string
				Input      json.RawMessage
			} `json:"content_block"`
			Delta struct {
				Partial string `json:"partial_json"`
			}
			Choices []struct {
				Index int `json:"index"`
				Delta struct {
					Calls []struct {
						Index    int
						Function struct{ Name, Arguments string }
					} `json:"tool_calls"`
				}
				Finish string `json:"finish_reason"`
			}
			Usage linkedUsage
		}
		if err := json.Unmarshal([]byte(data), &e); err != nil {
			return err
		}
		if messages {
			switch e.Type {
			case "content_block_start":
				if e.Block.Type == "tool_use" {
					f := get(callKey{0, e.Index})
					f.name = e.Block.Name
					f.initial = e.Block.Input

				}
			case "content_block_delta":
				if f := calls[callKey{0, e.Index}]; f != nil && e.Delta.Partial != "" {
					f.text.WriteString(e.Delta.Partial)

				}
			case "content_block_stop":
				if f := calls[callKey{0, e.Index}]; f != nil {
					accept(f, now)
					delete(calls, callKey{0, e.Index})
				}
			}
		} else if len(e.Choices) == 1 {
			choice := e.Choices[0].Index
			for _, delta := range e.Choices[0].Delta.Calls {
				if delta.Index < 0 {
					return errors.New("negative tool index")
				}
				f := get(callKey{choice, delta.Index})
				f.name += delta.Function.Name
				f.text.WriteString(delta.Function.Arguments)

			}
			if finish := e.Choices[0].Finish; finish != "" {
				// Finalize only the finishing choice's calls; the others are still streaming.
				found := false
				for k, f := range calls {
					if k.choice != choice {
						continue
					}
					found = true
					if finish == "tool_calls" {
						accept(f, now)
					}
					delete(calls, k)
				}
				if finish == "tool_calls" && !found {
					m.invalidCall = true
				}
			}
		}
		u := e.Usage
		if u.Timing != nil {
			m.queue, m.prefill = u.Timing.Queue, u.Timing.Prefill
			if u.Timing.Visible {
				if messages && u.Input != nil && u.CacheRead != nil && *u.Input >= 0 && *u.CacheRead >= 0 {
					m.fresh, m.reused, m.usageOK = *u.Input, *u.CacheRead, true
				}
				if !messages && u.Prompt != nil && u.Details.Cached != nil && *u.Details.Cached >= 0 && *u.Prompt >= *u.Details.Cached {
					m.fresh, m.reused, m.usageOK = *u.Prompt-*u.Details.Cached, *u.Details.Cached, true
				}
			}
		}
		return nil
	}
	_, _, err := consumeObservedSSE(reader, realClock{}, time.Now(), messages, t.chatStream, observe)
	return m, err
}
