package main

// Regression tests for Emma Gemini's cold review of rowan/runner-trust at 71433b6. Each case is a workflow, or a
// workflows directory, that 71433b6 passed although GitHub could read it as letting a pull request reach a
// self-hosted runner, or could read it differently from this checker.

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

const selfHostedPRJob = "jobs:\n  j:\n    runs-on: [self-hosted, m5]\n" + steps

// Finding 1: a line break YAML sees but a "\n" split does not, hiding pull_request inside a comment line.
func TestReviewHiddenLineBreaksFailClosed(t *testing.T) {
	for name, sep := range map[string]string{
		"bare CR":    "\r",
		"NEL U+0085": "\u0085",
		"LS U+2028":  "\u2028",
		"PS U+2029":  "\u2029",
		"VT":         "\x0b",
		"FF":         "\x0c",
		"NUL":        "\x00",
	} {
		t.Run(name, func(t *testing.T) {
			src := "on:\n  schedule:\n    - cron: '1 2 * * *'\n  # ok" + sep + "  pull_request:\n" + selfHostedPRJob
			if r := checkOne(t, src); len(r.violations) == 0 {
				t.Fatalf("accepted a workflow with %s hiding pull_request in a comment", name)
			}
		})
	}
	t.Run("UTF-8 BOM", func(t *testing.T) {
		if r := checkOne(t, "\ufeffon: schedule\n"+selfHostedPRJob); len(r.violations) == 0 {
			t.Fatal("accepted a workflow starting with a byte order mark")
		}
	})
}

// Finding 2: the directory GitHub reads must be read the same way, or refused.
func TestReviewWorkflowDirectoryFailsClosed(t *testing.T) {
	for dir, why := range map[string]string{
		"testdata/upper":   "an upper-case .YML workflow",
		"testdata/symlink": "a symlinked workflow",
		"testdata/subdir":  "a subdirectory",
		"testdata/stray":   "a file that is not a workflow",
	} {
		t.Run(dir, func(t *testing.T) {
			if fi, err := os.Lstat(dir); err != nil || !fi.IsDir() {
				t.Fatalf("fixture %s missing: %v", dir, err)
			}
			var out, errOut bytes.Buffer
			if code := run([]string{dir}, &out, &errOut); code != 1 {
				t.Fatalf("%s: exit %d with %s, want 1\n%s%s", dir, code, why, out.String(), errOut.String())
			}
		})
	}
}

// Finding 3: only exact GitHub-hosted image names, one per job, count as GitHub-hosted.
func TestReviewHostedLabelsAreAnExactList(t *testing.T) {
	for _, runsOn := range []string{"macos-m5", "ubuntu-fleet", "macos-latest-m5", "windows-tlc", "[macos-latest, macos-15]", "[ubuntu-latest, ubuntu-24.04]"} {
		t.Run(runsOn, func(t *testing.T) {
			if r := checkOne(t, "on: pull_request\njobs:\n  j:\n    runs-on: "+runsOn+"\n"+steps); r.policy == 0 {
				t.Fatalf("runs-on %s counted as GitHub-hosted on a pull request", runsOn)
			}
		})
	}
	for _, runsOn := range []string{"macos-latest", "ubuntu-latest", "[ubuntu-24.04]", "xcode-27", "ubuntu-slim", "windows-11-arm", "macos-26-intel"} {
		t.Run(runsOn, func(t *testing.T) {
			if r := checkOne(t, "on: pull_request\njobs:\n  j:\n    runs-on: "+runsOn+"\n"+steps); len(r.violations) != 0 {
				t.Fatalf("the GitHub-hosted runs-on %s was rejected: %q", runsOn, r.violations)
			}
		})
	}
}

// Finding 4: keys that differ only in case, escapes this reader does not decode as YAML does, a job with both
// runs-on and uses, and a local uses: outside .github/workflows/<name>.
func TestReviewAmbiguousWorkflowsFailClosed(t *testing.T) {
	hosted := "on: workflow_call\njobs:\n  inner:\n    runs-on: ubuntu-latest\n" + steps
	for _, tc := range []struct {
		name  string
		files []workflowFile
	}{
		{"On beside on", []workflowFile{{"wf.yml", []byte("on: schedule\nOn: pull_request\n" + selfHostedPRJob)}}},
		{"Runs-On beside runs-on", []workflowFile{{"wf.yml", []byte("on: pull_request\njobs:\n  j:\n    runs-on: ubuntu-latest\n    Runs-On: [self-hosted, m5]\n" + steps)}}},
		{"unknown escape \\a in a label", []workflowFile{{"wf.yml", []byte("on: pull_request\njobs:\n  j:\n    runs-on: \"macos-l\\atest\"\n" + steps)}}},
		{"unknown escape \\x in an event", []workflowFile{{"wf.yml", []byte("on: \"\\x73chedule\"\n" + selfHostedPRJob)}}},
		{"runs-on and uses", []workflowFile{{"wf.yml", []byte("on: pull_request\njobs:\n  j:\n    runs-on: ubuntu-latest\n    uses: other/repo/.github/workflows/x.yml@main\n")}}},
		{"uses escaping the workflows directory", []workflowFile{
			{"caller.yml", []byte("on: pull_request\njobs:\n  call:\n    uses: ./.github/workflows/../../evil/callee.yml\n")},
			{"callee.yml", []byte(hosted)}}},
		{"uses into a subdirectory", []workflowFile{
			{"caller.yml", []byte("on: pull_request\njobs:\n  call:\n    uses: ./.github/workflows/sub/callee.yml\n")},
			{"callee.yml", []byte(hosted)}}},
		{"uses outside .github", []workflowFile{
			{"caller.yml", []byte("on: pull_request\njobs:\n  call:\n    uses: ./evil/callee.yml\n")},
			{"callee.yml", []byte(hosted)}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if r := check(tc.files); len(r.violations) == 0 {
				t.Fatalf("accepted %s", tc.name)
			}
		})
	}
	// The escapes this reader decodes still read correctly.
	root, err := parseYAML("x.yml", []byte("k: \"a\\\\b\\\"c\\/d\\te\\nf\"\n"))
	if err != nil {
		t.Fatal(err)
	}
	if v := root.get("k").value; v != "a\\b\"c/d\te\nf" {
		t.Fatalf("supported escapes decoded to %q", v)
	}
}

// Finding 5: refs/pull/N/merge can lag a force-push, so the trusted workflow must prove the merge commit it checked
// has the pull request's current head as its second parent.
func TestReviewRunnerTrustChecksTheCurrentHead(t *testing.T) {
	data, err := os.ReadFile("../../.github/workflows/runner-trust.yml")
	if err != nil {
		t.Fatal(err)
	}
	root, err := parseYAML("runner-trust.yml", data)
	if err != nil {
		t.Fatal(err)
	}
	var prCheckout, verify *node
	for _, st := range root.get("jobs").get("runner-trust").get("steps").items {
		if st.get("with").get("path") != nil && st.get("with").get("path").value == "pr" {
			prCheckout = st
		}
		if run := st.get("run"); run != nil && strings.Contains(run.value, "HEAD^2") {
			verify = st
		}
	}
	if prCheckout == nil || prCheckout.get("with").get("fetch-depth") == nil || prCheckout.get("with").get("fetch-depth").value != "2" {
		t.Fatal("the pull request checkout must fetch the merge commit's parents (fetch-depth: 2)")
	}
	if verify == nil || verify.get("env").get("HEAD_SHA") == nil || verify.get("env").get("HEAD_SHA").value != "${{ github.event.pull_request.head.sha }}" {
		t.Fatal("no step compares the merge commit's second parent with github.event.pull_request.head.sha")
	}
}

// Emma Gemini's re-read of 4a2dcfd: a trailing slash must not hide a symlinked parent directory.
func TestReviewTrailingSlashStillChecksTheParent(t *testing.T) {
	for _, dir := range []string{"testdata/linkparent/workflows", "testdata/linkparent/workflows/", "testdata/linkparent/workflows//"} {
		var out, errOut bytes.Buffer
		if code := run([]string{dir}, &out, &errOut); code != 1 || !strings.Contains(errOut.String(), "is a symlink") {
			t.Errorf("%s: exit %d, want 1 for a symlinked parent\n%s%s", dir, code, out.String(), errOut.String())
		}
	}
	var out, errOut bytes.Buffer
	if code := run([]string{"testdata/tree/workflows/"}, &out, &errOut); code != 0 {
		t.Errorf("testdata/tree/workflows/: exit %d, want 0\n%s%s", code, out.String(), errOut.String())
	}
}
