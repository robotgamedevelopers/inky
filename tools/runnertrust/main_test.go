package main

import (
	"bytes"
	"strings"
	"testing"
)

func checkOne(t *testing.T, src string) report {
	t.Helper()
	return check([]workflowFile{{name: "wf.yml", data: []byte(src)}})
}

const steps = "    steps:\n      - run: true\n"

func TestSelfHostedJobsNeedTrustedTriggers(t *testing.T) {
	for _, tc := range []struct {
		name, on, runsOn string
		wantFail         bool
		wantText         string
	}{
		{"pull_request reaches an M5 job", "on:\n  pull_request:\n", "[self-hosted, macOS, ARM64, m5]", true, "pull_request"},
		{"pull_request_target reaches a fleet job", "on:\n  pull_request_target:\n", "[self-hosted, Linux, X64, fleet, tlc]", true, "pull_request_target"},
		{"issue_comment", "on: issue_comment\n", "self-hosted", true, "issue_comment"},
		{"workflow_run", "on:\n  workflow_run:\n    workflows: [ci]\n", "[self-hosted]", true, "workflow_run"},
		{"workflow_call inherits unknown callers", "on: workflow_call\n", "[self-hosted]", true, "workflow_call"},
		{"pull_request in a flow list", "on: [schedule, pull_request]\n", "[self-hosted, m5]", true, "pull_request"},
		{"push to any branch", "on: push\n", "[self-hosted, m5]", true, "push (to any branch or tag"},
		{"push to a branch pattern", "on:\n  push:\n    branches: ['**']\n", "[self-hosted, m5]", true, "only main is trusted"},
		{"push with tags", "on:\n  push:\n    branches: [main]\n    tags: ['v*']\n", "[self-hosted, m5]", true, "with tags"},
		{"push with branches-ignore", "on:\n  push:\n    branches-ignore: [dev]\n", "[self-hosted, m5]", true, "branches-ignore"},
		{"M5 label without self-hosted", "on: pull_request\n", "[macOS, ARM64, m5]", true, "not provably GitHub-hosted"},
		{"hosted label mixed with self-hosted", "on: pull_request\n", "[macos-latest, self-hosted]", true, "pull_request"},
		{"runner group", "on: pull_request\n", "\n      group: fleet", true, "runner group"},
		{"flow runner group", "on: pull_request\n", "{group: fleet, labels: m5}", true, "runner group"},
		{"expression", "on: pull_request\n", "${{ matrix.os }}", true, "expression"},
		{"quoted on key", "\"on\":\n  pull_request:\n", "[self-hosted]", true, "pull_request"},
		{"schedule and dispatch", "on:\n  schedule:\n    - cron: '1 2 * * *'\n  workflow_dispatch:\n", "[self-hosted, m5]", false, ""},
		{"push to main", "on:\n  push:\n    branches: main\n", "[self-hosted, m5]", false, ""},
		{"pull_request on a hosted image", "on: pull_request\n", "macos-latest", false, ""},
		{"pull_request on hosted images", "on: [pull_request, pull_request_target]\n", "[ubuntu-24.04]", false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := tc.on + "jobs:\n  j:\n    runs-on: " + tc.runsOn + "\n" + steps
			r := checkOne(t, src)
			if got := len(r.violations) > 0; got != tc.wantFail {
				t.Fatalf("violations %q, want failure %v\n%s", r.violations, tc.wantFail, src)
			}
			if tc.wantFail && !strings.Contains(r.violations[0], tc.wantText) {
				t.Fatalf("violation %q does not mention %q", r.violations[0], tc.wantText)
			}
		})
	}
}

func TestIfConditionsAreNotCredited(t *testing.T) {
	src := "on: pull_request\njobs:\n  m5:\n    if: github.event.pull_request.head.repo.full_name == github.repository\n    runs-on: [self-hosted, m5]\n" + steps
	if r := checkOne(t, src); len(r.violations) != 1 {
		t.Fatalf("an if: must not exempt a self-hosted pull-request job, got %q", r.violations)
	}
}

func TestReusableWorkflows(t *testing.T) {
	caller := "on: pull_request\njobs:\n  call:\n    uses: ./.github/workflows/callee.yml\n"
	callee := func(runsOn string) string {
		return "on: workflow_call\njobs:\n  inner:\n    runs-on: " + runsOn + "\n" + steps
	}
	for _, tc := range []struct {
		name     string
		files    []workflowFile
		wantFail int
	}{
		{"local callee on self-hosted", []workflowFile{{"caller.yml", []byte(caller)}, {"callee.yml", []byte(callee("[self-hosted, m5]"))}}, 2},
		{"local callee on hosted", []workflowFile{{"caller.yml", []byte(caller)}, {"callee.yml", []byte(callee("ubuntu-latest"))}}, 0},
		{"local callee missing", []workflowFile{{"caller.yml", []byte(caller)}}, 1},
		{"remote callee", []workflowFile{{"caller.yml", []byte("on: pull_request\njobs:\n  call:\n    uses: other/repo/.github/workflows/x.yml@main\n")}}, 1},
		{"recursive callee", []workflowFile{{"callee.yml", []byte("on: workflow_call\njobs:\n  again:\n    uses: ./.github/workflows/callee.yml\n")}}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if r := check(tc.files); len(r.violations) != tc.wantFail {
				t.Fatalf("got %d violations %q, want %d", len(r.violations), r.violations, tc.wantFail)
			}
		})
	}
}

func TestUnsupportedOrMalformedWorkflowsFail(t *testing.T) {
	for name, src := range map[string]string{
		"no triggers":       "jobs:\n  j:\n    runs-on: ubuntu-latest\n",
		"no jobs":           "on: schedule\n",
		"job without runs":  "on: schedule\njobs:\n  j:\n    steps: []\n",
		"anchor":            "on: &t pull_request\njobs:\n  j:\n    runs-on: ubuntu-latest\n",
		"alias":             "x: &a pull_request\non: *a\njobs:\n  j:\n    runs-on: ubuntu-latest\n",
		"merge key":         "on: schedule\njobs:\n  j:\n    <<: {runs-on: x}\n    runs-on: ubuntu-latest\n",
		"duplicate on":      "on: schedule\non: pull_request\njobs:\n  j:\n    runs-on: [self-hosted]\n",
		"duplicate job key": "on: schedule\njobs:\n  j:\n    runs-on: [self-hosted]\n    runs-on: [self-hosted]\n",
		"tab indentation":   "on: schedule\njobs:\n\tj:\n    runs-on: ubuntu-latest\n",
		"second document":   "on: schedule\njobs:\n  j:\n    runs-on: ubuntu-latest\n---\non: pull_request\n",
		"multi-line flow":   "on: [schedule,\n  pull_request]\njobs:\n  j:\n    runs-on: ubuntu-latest\n",
		"continued scalar":  "on: schedule\njobs:\n  j:\n    runs-on: self\n      hosted\n",
		"complex key":       "? on\n: pull_request\njobs:\n  j:\n    runs-on: ubuntu-latest\n",
		"tag":               "on: !!str pull_request\njobs:\n  j:\n    runs-on: ubuntu-latest\n",
		"directive":         "%YAML 1.2\n---\non: schedule\njobs:\n  j:\n    runs-on: ubuntu-latest\n",
		"unclosed quote":    "on: 'pull_request\njobs:\n  j:\n    runs-on: ubuntu-latest\n",
	} {
		t.Run(name, func(t *testing.T) {
			if r := checkOne(t, src); len(r.violations) == 0 {
				t.Fatalf("accepted:\n%s", src)
			}
		})
	}
}

func TestParserReadsWorkflowShapes(t *testing.T) {
	src := `# comment
name: x
on:
  schedule:
    - cron: '17 6 * * *' # daily
  workflow_dispatch:
jobs:
  a:
    runs-on: [self-hosted, "m5"]
    env:
      Q: "a \"b\" # c"
    steps:
    - uses: actions/checkout@abc # v1
      with:
        fetch-depth: 0
    - name: script
      run: |
        echo "on: pull_request"
          indented # not a comment

        tail
    - run: >-
        folded
  b:
    needs: [a]
    runs-on: ubuntu-latest
    steps:
      - - nested
`
	root, err := parseYAML("x.yml", []byte(src))
	if err != nil {
		t.Fatal(err)
	}
	if got := root.get("on").keys; strings.Join(got, ",") != "schedule,workflow_dispatch" {
		t.Fatalf("on keys %v", got)
	}
	if c := root.get("on").get("schedule").items[0].get("cron").value; c != "17 6 * * *" {
		t.Fatalf("cron %q", c)
	}
	a := root.get("jobs").get("a")
	if q := a.get("env").get("Q").value; q != `a "b" # c` {
		t.Fatalf("Q %q", q)
	}
	if ro := a.get("runs-on"); len(ro.items) != 2 || ro.items[1].value != "m5" {
		t.Fatalf("runs-on %+v", ro)
	}
	st := a.get("steps").items
	if len(st) != 3 || st[0].get("with").get("fetch-depth").value != "0" {
		t.Fatalf("steps %+v", st)
	}
	if run := st[1].get("run").value; run != "echo \"on: pull_request\"\n  indented # not a comment\n\ntail" {
		t.Fatalf("run %q", run)
	}
	if got := strings.Join(root.get("jobs").keys, ","); got != "a,b" {
		t.Fatalf("jobs %s", got)
	}
	if n := root.get("jobs").get("b").get("steps").items[0]; n.kind != seqNode || n.items[0].value != "nested" {
		t.Fatalf("nested sequence %+v", n)
	}
}

// The negative control: the audit's fork-exclusion-by-if: workflow must make the checker fail.
func TestFixtureViolationFails(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"testdata/bad"}, &out, &errOut); code != 1 {
		t.Fatalf("exit %d, want 1\n%s%s", code, out.String(), errOut.String())
	}
	if !strings.Contains(errOut.String(), `job "m5"`) || !strings.Contains(errOut.String(), "pull_request") {
		t.Fatalf("the violation does not name the m5 job and pull_request:\n%s", errOut.String())
	}
	if strings.Contains(errOut.String(), `job "unit"`) {
		t.Fatalf("the GitHub-hosted unit job was flagged:\n%s", errOut.String())
	}
}

func TestFixtureTrustedPasses(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"testdata/good"}, &out, &errOut); code != 0 {
		t.Fatalf("exit %d, want 0\n%s%s", code, out.String(), errOut.String())
	}
}

// The repository's own workflows must pass, and must still contain the self-hosted jobs this guard is about.
func TestRepositoryWorkflowsPass(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"../../.github/workflows"}, &out, &errOut); code != 0 {
		t.Fatalf("exit %d, want 0\n%s%s", code, out.String(), errOut.String())
	}
	if !strings.Contains(out.String(), "nightly.yml: on [schedule workflow_dispatch] (trusted triggers only)") {
		t.Fatalf("nightly.yml summary missing:\n%s", out.String())
	}
}

func TestUsage(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run(nil, &out, &errOut); code != 2 {
		t.Fatalf("exit %d, want 2", code)
	}
	if code := run([]string{"testdata/no-such-dir"}, &out, &errOut); code != 1 {
		t.Fatalf("missing path: exit %d, want 1", code)
	}
	if code := run([]string{"testdata"}, &out, &errOut); code != 1 {
		t.Fatalf("a directory with no workflows: exit %d, want 1", code)
	}
}

func TestWantViolationMode(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"-want-violation", "testdata/bad"}, &out, &errOut); code != 0 {
		t.Fatalf("the planted violation was not caught: exit %d\n%s%s", code, out.String(), errOut.String())
	}
	if code := run([]string{"-want-violation", "testdata/good"}, &out, &errOut); code != 1 {
		t.Fatalf("a clean directory satisfied the negative control: exit %d", code)
	}
	// An unreadable workflow is not a trigger-rule violation, so it cannot satisfy the negative control.
	r := checkOne(t, "on: &a pull_request\njobs:\n  j:\n    runs-on: [self-hosted]\n")
	if len(r.violations) != 1 || r.policy != 0 {
		t.Fatalf("parse error counted as a policy violation: %d %q", r.policy, r.violations)
	}
}

// Mutation test on the repository's real workflows, in memory: moving a ci.yml job onto the M5, or letting a pull
// request start nightly.yml, must each be caught.
func TestRepositoryWorkflowMutationsFail(t *testing.T) {
	files, err := readWorkflows("../../.github/workflows")
	if err != nil {
		t.Fatal(err)
	}
	mutate := func(base, from, to string) []workflowFile {
		var out []workflowFile
		found := false
		for _, f := range files {
			if strings.HasSuffix(f.name, "/"+base) {
				if !bytes.Contains(f.data, []byte(from)) {
					t.Fatalf("%s no longer contains %q", base, from)
				}
				f = workflowFile{f.name, bytes.Replace(f.data, []byte(from), []byte(to), 1)}
				found = true
			}
			out = append(out, f)
		}
		if !found {
			t.Fatalf("%s not found", base)
		}
		return out
	}
	for _, tc := range []struct {
		name  string
		files []workflowFile
		want  int
	}{
		{"ci.yml unit on the M5", mutate("ci.yml", "runs-on: macos-latest", "runs-on: [self-hosted, macOS, ARM64, m5]"), 1},
		{"tla.yml per-pull-request TLA on the fleet", mutate("tla.yml", "  tla:\n    runs-on: ubuntu-latest", "  tla:\n    runs-on: [self-hosted, Linux, X64, fleet, tlc]"), 1},
		{"nightly.yml on pull_request", mutate("nightly.yml", "  workflow_dispatch:\n", "  workflow_dispatch:\n  pull_request:\n"), 7},
		{"dependency-audit.yml on pull_request_target", mutate("dependency-audit.yml", "  workflow_dispatch:\n", "  workflow_dispatch:\n  pull_request_target:\n"), 2},
		{"nightly.yml on push to every branch", mutate("nightly.yml", "  workflow_dispatch:\n", "  workflow_dispatch:\n  push:\n"), 7},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if r := check(tc.files); r.policy != tc.want || len(r.violations) != tc.want {
				t.Fatalf("got %d policy violations %q, want %d", r.policy, r.violations, tc.want)
			}
		})
	}
}
