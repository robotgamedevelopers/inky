package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"slices"
	"sort"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v5"
)

type turnLink struct {
	Trajectory string `json:"trajectory"`
	ID         string `json:"id"`
	Parent     string `json:"parent"`
	RequestMS  *int64 `json:"request_ms"`
	ToolStart  *int64 `json:"tool_start_ms"`
	ToolReturn *int64 `json:"tool_return_ms"`
}
type linkedTurn struct {
	needsTool  bool
	link       turnLink
	parent     *linkedTurn
	endpoint   string
	body       []byte
	schemas    map[string]*jsonschema.Schema
	chatStream chatStreamOptions
}
type turnKey struct{ trajectory, id string }

var opaqueID = regexp.MustCompile("^[A-Za-z0-9_-]{1,128}$")

const maxStamp = int64(1<<53 - 1)

func prepareLinked(cards []Card) ([]*linkedTurn, error) {
	compiled := map[string]*jsonschema.Schema{}
	var turns []*linkedTurn
	byID := map[turnKey]*linkedTurn{}
	for _, card := range cards {
		for _, entry := range card.Turns {
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(entry.Request, &obj); err != nil {
				return nil, err
			}
			var l turnLink
			if err := json.Unmarshal(obj["inky_link"], &l); err != nil {
				return nil, fmt.Errorf("missing or invalid inky_link in %s: %w", entry.CardID, err)
			}
			if !opaqueID.MatchString(l.Trajectory) || !opaqueID.MatchString(l.ID) || l.RequestMS == nil || *l.RequestMS < 0 || *l.RequestMS > maxStamp {
				return nil, errors.New("invalid linked identity or request_ms")
			}
			if l.Parent == "" {
				if l.ToolStart != nil || l.ToolReturn != nil {
					return nil, errors.New("root has a tool interval")
				}
			} else if !opaqueID.MatchString(l.Parent) || l.ToolStart == nil || l.ToolReturn == nil || *l.ToolStart < 0 || *l.ToolStart > *l.ToolReturn || *l.ToolReturn > *l.RequestMS {
				return nil, fmt.Errorf("invalid tool interval on %s", l.ID)
			}
			key := turnKey{l.Trajectory, l.ID}
			if byID[key] != nil {
				return nil, fmt.Errorf("duplicate turn %v", key)
			}
			if entry.Endpoint != "/v1/chat/completions" && entry.Endpoint != "/v1/messages" {
				return nil, fmt.Errorf("unsupported endpoint %q", entry.Endpoint)
			}
			delete(obj, "inky_link")
			obj["stream"] = json.RawMessage("true")
			obj["inky_replay_metrics"] = json.RawMessage("true")
			body, err := json.Marshal(obj)
			if err != nil {
				return nil, err
			}
			t := &linkedTurn{needsTool: entry.Response.FinishReason == "tool_calls" || entry.Response.FinishReason == "tool_use", link: l, endpoint: entry.Endpoint, body: body, schemas: map[string]*jsonschema.Schema{}}
			var params struct {
				Tools []struct {
					Name        string
					InputSchema json.RawMessage `json:"input_schema"`
					Function    struct {
						Name       string
						Parameters json.RawMessage
					}
				}
				N             int `json:"n"`
				StreamOptions struct {
					Include bool `json:"include_usage"`
				} `json:"stream_options"`
			}
			if err = json.Unmarshal(body, &params); err != nil {
				return nil, err
			}
			for _, tool := range params.Tools {
				name, raw := tool.Name, tool.InputSchema
				if entry.Endpoint == "/v1/chat/completions" {
					name, raw = tool.Function.Name, tool.Function.Parameters
				}
				if name == "" || t.schemas[name] != nil {
					return nil, fmt.Errorf("missing or duplicate tool name on %s", l.ID)
				}
				if len(raw) == 0 {
					raw = json.RawMessage("{}")
				}
				schema := compiled[string(raw)]
				if schema == nil {
					compiler := jsonschema.NewCompiler()
					compiler.LoadURL = func(string) (io.ReadCloser, error) {
						return nil, errors.New("external tool schema reference unsupported in replay")
					}
					const uri = "https://replay.invalid/schema"
					if err := compiler.AddResource(uri, bytes.NewReader(raw)); err != nil {
						return nil, err
					}
					schema, err = compiler.Compile(uri)
					if err != nil {
						return nil, fmt.Errorf("tool schema %s: %w", name, err)
					}
					compiled[string(raw)] = schema
				}
				t.schemas[name] = schema
			}
			t.chatStream = newChatStreamOptions(params.StreamOptions.Include, params.N)
			turns = append(turns, t)
			byID[key] = t
		}
	}
	if len(turns) == 0 {
		return nil, errors.New("empty linked replay")
	}
	// Resolve once before starting the clock. A trajectory has one root and can fork.
	roots := map[string]bool{}
	for _, t := range turns {
		l := t.link
		if l.Parent == "" {
			if roots[l.Trajectory] {
				return nil, fmt.Errorf("multiple roots for %s", l.Trajectory)
			}
			roots[l.Trajectory] = true
			continue
		}
		p := byID[turnKey{l.Trajectory, l.Parent}]
		if p == nil || *l.ToolStart < *p.link.RequestMS {
			return nil, fmt.Errorf("missing parent or noncausal timestamps for %s", l.ID)
		}
		t.parent = p
		p.needsTool = true
	}
	checked := map[*linkedTurn]bool{}
	for _, t := range turns {
		path := map[*linkedTurn]bool{}
		for n := t; n != nil && !checked[n]; n = n.parent {
			if path[n] {
				return nil, fmt.Errorf("cycle at %s", n.link.ID)
			}
			path[n] = true
		}
		for n := range path {
			checked[n] = true
		}
	}
	sort.SliceStable(turns, func(i, j int) bool { return *turns[i].link.RequestMS < *turns[j].link.RequestMS })
	if *turns[len(turns)-1].link.RequestMS-*turns[0].link.RequestMS > int64((time.Duration(1<<63-1))/time.Millisecond) {
		return nil, errors.New("trace exceeds duration range")
	}
	return turns, nil
}

type linkResult struct {
	done                       chan struct{}
	end                        time.Time
	failed, blocked, throttled bool
	metrics                    linkedStream
}
type distribution struct {
	N             int
	P50, P95, P99 float64
}

func distributionOf(xs []float64) *distribution {
	if len(xs) == 0 {
		return nil
	}
	sort.Float64s(xs)
	return &distribution{len(xs), percentileMs(xs, .5), percentileMs(xs, .95), percentileMs(xs, .99)}
}

type linkedReport struct {
	Lanes, Turns, CompletedTrajectories, Trajectories, Failed, Blocked, HTTP429 int
	ElapsedMS, TrajectoriesPerHour                                              float64
	ReturnToFirstTokenMS, ReturnToValidArgsMS, QueueMS, PrefillMS               *distribution
	MeasuredUsageTurns, FreshTokens, ReusedTokens                               int
	RestoreMS                                                                   *float64
	SpillBytesWritten                                                           *uint64
}
type spillSample struct {
	Restore *uint64 `json:"spill_restore_us_total"`
	Written *uint64 `json:"spill_bytes_written_total"`
}

func sampleSpill(ctx context.Context, c *http.Client, base, key string) spillSample {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", base+"/health", nil)
	if err != nil {
		return spillSample{}
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := c.Do(req)
	if err != nil {
		return spillSample{}
	}
	defer resp.Body.Close()
	var s spillSample
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&s) != nil {
		return spillSample{}
	}
	return s
}
func waitUntil(ctx context.Context, at time.Time) error {
	timer := time.NewTimer(time.Until(at))
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}
func runLinkedTurn(ctx context.Context, c *http.Client, base, key string, t *linkedTurn, r, pr *linkResult, slots chan struct{}, arrival time.Time) {
	defer close(r.done)

	var returned time.Time
	if pr != nil {
		<-pr.done
		if pr.failed || pr.blocked {
			r.blocked = true
			return
		}
		returned = pr.end.Add(time.Duration(*t.link.ToolReturn-*t.link.ToolStart) * time.Millisecond)
		arrival = returned.Add(time.Duration(*t.link.RequestMS-*t.link.ToolReturn) * time.Millisecond)
	}
	if waitUntil(ctx, arrival) != nil {
		r.failed = true
		return
	}
	select {
	case slots <- struct{}{}:
	case <-ctx.Done():
		r.failed = true
		return
	}
	defer func() { <-slots }()
	req, err := http.NewRequestWithContext(ctx, "POST", base+t.endpoint, bytes.NewReader(t.body))
	if err != nil {
		r.failed = true
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Inky-Card-Id", t.link.Trajectory)
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := c.Do(req)
	if err != nil {
		r.failed = true
		return
	}
	defer resp.Body.Close()
	r.throttled = resp.StatusCode == http.StatusTooManyRequests
	if resp.StatusCode != http.StatusOK {
		r.failed = true
		return
	}
	r.metrics, err = readLinked(resp.Body, t, returned)
	r.end = time.Now()
	r.failed = err != nil || r.metrics.invalidCall || (t.needsTool && !r.metrics.validCall)
}

func linkedSweep(ctx context.Context, cards []Card, lanes []int, url, key string, c *http.Client, w io.Writer) error {
	turns, err := prepareLinked(cards)
	if err != nil {
		return err
	}
	if c == nil {
		c = replayHTTPClient(slices.Max(lanes))
		defer c.CloseIdleConnections()
	}
	base := normalizeBaseURL(url)
	failures := 0
	for _, n := range lanes {
		results := map[*linkedTurn]*linkResult{}
		for _, t := range turns {
			results[t] = &linkResult{done: make(chan struct{})}
		}
		slots := make(chan struct{}, n)
		before := sampleSpill(ctx, c, base, key)
		start := time.Now()
		for _, t := range turns {
			arrival := start.Add(time.Duration(*t.link.RequestMS-*turns[0].link.RequestMS) * time.Millisecond)
			go runLinkedTurn(ctx, c, base, key, t, results[t], results[t.parent], slots, arrival)
		}
		report := linkedReport{Lanes: n, Turns: len(turns)}
		traj := map[string]bool{}
		var first, args, queue, prefill []float64
		for _, t := range turns {
			r := results[t]
			<-r.done
			id := t.link.Trajectory
			if _, ok := traj[id]; !ok {
				traj[id] = true
			}
			if r.throttled {
				report.HTTP429++
			}
			if r.blocked {
				report.Blocked++
				traj[id] = false
				continue
			}
			if r.failed {
				report.Failed++
				traj[id] = false
				continue
			}
			m := r.metrics
			if m.first != nil {
				first = append(first, *m.first)
			}
			if m.args != nil {
				args = append(args, *m.args)
			}
			if m.queue != nil {
				queue = append(queue, *m.queue)
			}
			if m.prefill != nil {
				prefill = append(prefill, *m.prefill)
			}
			if m.usageOK {
				report.MeasuredUsageTurns++
				report.FreshTokens += m.fresh
				report.ReusedTokens += m.reused
			}
		}
		elapsed := time.Since(start)
		report.ElapsedMS = float64(elapsed) / float64(time.Millisecond)
		after := sampleSpill(ctx, c, base, key)
		if before.Restore != nil && after.Restore != nil && *after.Restore >= *before.Restore {
			v := float64(*after.Restore-*before.Restore) / 1000
			report.RestoreMS = &v
		}
		if before.Written != nil && after.Written != nil && *after.Written >= *before.Written {
			v := *after.Written - *before.Written
			report.SpillBytesWritten = &v
		}
		report.Trajectories = len(traj)
		for _, ok := range traj {
			if ok {
				report.CompletedTrajectories++
			}
		}
		report.TrajectoriesPerHour = float64(report.CompletedTrajectories) / elapsed.Hours()
		report.ReturnToFirstTokenMS = distributionOf(first)
		report.ReturnToValidArgsMS = distributionOf(args)
		report.QueueMS = distributionOf(queue)
		report.PrefillMS = distributionOf(prefill)
		if err := json.NewEncoder(w).Encode(report); err != nil {
			return err
		}
		failures += report.Failed
	}
	if failures > 0 {
		return fmt.Errorf("%d linked requests failed", failures)
	}
	return nil
}
