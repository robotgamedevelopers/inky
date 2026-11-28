// Command runnertrust fails when a GitHub Actions job that may run on a self-hosted runner can be started by a
// trigger that runs unreviewed code (roadmap t-au-runner-trust, audit U2/U3).
//
// A job counts as GitHub-hosted only when every runs-on label is a GitHub-hosted image name (ubuntu-*, macos-*,
// windows-*). Anything else counts as self-hosted: the self-hosted label, inky's fleet and M5 labels, a runner group,
// a ${{ }} expression, and a reusable workflow from another repository. A workflow with such a job may be triggered
// only by schedule, workflow_dispatch, or push restricted to branches: [main]. GitHub runs scheduled and pushed-to-
// main workflows from the default branch, so their content has been reviewed and merged, and workflow_dispatch needs
// write access. Job-level if: conditions are never credited: on pull_request the workflow file comes from the pull
// request, so its author controls them.
//
// Usage: runnertrust [-want-violation] PATH... where each PATH is a workflow file or a directory of *.yml and *.yaml
// workflows. Exit 0 when every workflow passes, 1 on any violation or unreadable workflow, 2 on a usage error.
// With -want-violation (the negative control) the result inverts: exit 0 only when a trigger-rule violation is found.
package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// trustedEvents run only reviewed code or need a trusted actor. push is trusted only with branches: [main].
var trustedEvents = map[string]bool{"schedule": true, "workflow_dispatch": true, "push": true}

var hostedLabel = regexp.MustCompile(`^(ubuntu|macos|windows)-[0-9a-z][0-9a-z.\-]*$`)

type workflowFile struct {
	name string
	data []byte
}

type workflow struct {
	name      string
	untrusted []string // the triggers that can run unreviewed code, with reasons
	triggers  []string
	jobs      []job
}

type job struct {
	id     string
	runsOn string // a description of runs-on, or of the reusable workflow
	hosted bool
	why    string // why the job is not provably GitHub-hosted
	uses   string // a local reusable workflow this job calls
}

type report struct {
	workflows   int
	selfHosted  int
	policy      int // violations of the trigger rule itself, as opposed to unreadable workflows
	violations  []string
	summaryLine []string
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	wantViolation := len(args) > 0 && args[0] == "-want-violation"
	if wantViolation {
		args = args[1:]
	}
	if len(args) == 0 {
		fmt.Fprintln(stderr, "usage: runnertrust [-want-violation] PATH... (workflow files or directories of them)")
		return 2
	}
	var files []workflowFile
	for _, a := range args {
		fs, err := readWorkflows(a)
		if err != nil {
			fmt.Fprintf(stderr, "runner-trust: %v\n", err)
			return 1
		}
		files = append(files, fs...)
	}
	r := check(files)
	for _, l := range r.summaryLine {
		fmt.Fprintln(stdout, l)
	}
	if wantViolation {
		// The negative control: a planted violation must be caught as a trigger-rule violation, not merely as an
		// unreadable file, or the guard could be passing vacuously.
		for _, v := range r.violations {
			fmt.Fprintf(stdout, "runner-trust: caught %s\n", v)
		}
		if r.policy == 0 {
			fmt.Fprintln(stderr, "runner-trust: FAIL the negative control found no trigger-rule violation")
			return 1
		}
		fmt.Fprintf(stdout, "runner-trust: ok, the negative control was rejected with %d violation(s)\n", r.policy)
		return 0
	}
	if len(r.violations) > 0 {
		for _, v := range r.violations {
			fmt.Fprintf(stderr, "runner-trust: FAIL %s\n", v)
		}
		fmt.Fprintf(stderr, "runner-trust: %d violation(s) in %d workflow(s)\n", len(r.violations), r.workflows)
		return 1
	}
	fmt.Fprintf(stdout, "runner-trust: ok, %d workflow(s), %d self-hosted job(s), every one reachable only from schedule, workflow_dispatch or push to main\n", r.workflows, r.selfHosted)
	return 0
}

func readWorkflows(path string) ([]workflowFile, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	paths := []string{path}
	if st.IsDir() {
		paths = nil
		entries, err := os.ReadDir(path)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			if ext := filepath.Ext(e.Name()); !e.IsDir() && (ext == ".yml" || ext == ".yaml") {
				paths = append(paths, filepath.Join(path, e.Name()))
			}
		}
		if len(paths) == 0 {
			return nil, fmt.Errorf("%s: no *.yml or *.yaml workflow files", path)
		}
	}
	var out []workflowFile
	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		out = append(out, workflowFile{name: p, data: data})
	}
	return out, nil
}

func check(files []workflowFile) report {
	var r report
	byBase := map[string]*workflow{}
	var wfs []*workflow
	for _, f := range files {
		r.workflows++
		w, err := parseWorkflow(f)
		if err != nil {
			r.violations = append(r.violations, err.Error())
			continue
		}
		wfs = append(wfs, w)
		byBase[filepath.Base(f.name)] = w
	}
	for _, w := range wfs {
		selfHosted := 0
		for _, j := range w.jobs {
			ok, why := jobHosted(j, byBase, map[string]bool{w.name: true})
			if ok {
				continue
			}
			selfHosted++
			if len(w.untrusted) > 0 {
				r.policy++
				r.violations = append(r.violations, fmt.Sprintf("%s: job %q %s, but the workflow can be started by %s; self-hosted jobs may run only from schedule, workflow_dispatch or push to main",
					w.name, j.id, why, strings.Join(w.untrusted, ", ")))
			}
		}
		r.selfHosted += selfHosted
		trust := "trusted triggers only"
		if len(w.untrusted) > 0 {
			trust = "untrusted triggers: every job must be GitHub-hosted"
		}
		r.summaryLine = append(r.summaryLine, fmt.Sprintf("%s: on [%s] (%s); %d job(s), %d self-hosted",
			w.name, strings.Join(w.triggers, " "), trust, len(w.jobs), selfHosted))
	}
	return r
}

// jobHosted reports whether a job provably runs only on GitHub-hosted runners, following local reusable workflows.
func jobHosted(j job, byBase map[string]*workflow, seen map[string]bool) (bool, string) {
	if j.uses == "" {
		return j.hosted, j.why
	}
	callee, ok := byBase[filepath.Base(j.uses)]
	if !ok {
		return false, fmt.Sprintf("calls %s, which is not among the checked workflows", j.uses)
	}
	if seen[callee.name] {
		return false, fmt.Sprintf("calls %s recursively", j.uses)
	}
	seen[callee.name] = true
	defer delete(seen, callee.name)
	for _, cj := range callee.jobs {
		if ok, why := jobHosted(cj, byBase, seen); !ok {
			return false, fmt.Sprintf("calls %s, whose job %q %s", j.uses, cj.id, why)
		}
	}
	return true, ""
}

func parseWorkflow(f workflowFile) (*workflow, error) {
	root, err := parseYAML(f.name, f.data)
	if err != nil {
		return nil, err
	}
	w := &workflow{name: f.name}
	on := root.get("on")
	if on == nil {
		return nil, fmt.Errorf("%s: no on: triggers", f.name)
	}
	events := map[string]*node{}
	switch on.kind {
	case scalarNode:
		events[on.value] = nil
	case seqNode:
		for _, it := range on.items {
			if it.kind != scalarNode {
				return nil, fmt.Errorf("%s:%d: on: sequence entries must be event names", f.name, it.line)
			}
			events[it.value] = nil
		}
	case mapNode:
		for _, k := range on.keys {
			events[k] = on.vals[k]
		}
	default:
		return nil, fmt.Errorf("%s: on: is empty", f.name)
	}
	names := make([]string, 0, len(events))
	for e := range events {
		names = append(names, e)
	}
	sort.Strings(names)
	w.triggers = names
	for _, e := range names {
		if reason := untrustedReason(e, events[e]); reason != "" {
			w.untrusted = append(w.untrusted, reason)
		}
	}
	jobs := root.get("jobs")
	if jobs == nil || jobs.kind != mapNode || len(jobs.keys) == 0 {
		return nil, fmt.Errorf("%s: no jobs", f.name)
	}
	for _, id := range jobs.keys {
		jn := jobs.vals[id]
		if jn.kind != mapNode {
			return nil, fmt.Errorf("%s: job %q is not a mapping", f.name, id)
		}
		j := job{id: id}
		ro, uses := jn.get("runs-on"), jn.get("uses")
		switch {
		case ro != nil:
			j.hosted, j.runsOn, j.why = classifyRunsOn(ro)
		case uses != nil && uses.kind == scalarNode && strings.HasPrefix(uses.value, "./"):
			j.uses = uses.value
		case uses != nil && uses.kind == scalarNode:
			j.why = fmt.Sprintf("calls the reusable workflow %s from another repository, which may pick any runner", uses.value)
		default:
			return nil, fmt.Errorf("%s: job %q has neither runs-on nor uses", f.name, id)
		}
		w.jobs = append(w.jobs, j)
	}
	return w, nil
}

// untrustedReason is empty when the event runs only reviewed code or needs a trusted actor.
func untrustedReason(event string, cfg *node) string {
	if !trustedEvents[event] {
		return event
	}
	if event != "push" {
		return ""
	}
	if cfg == nil || cfg.kind != mapNode {
		return "push (to any branch or tag; restrict it with branches: [main])"
	}
	for _, k := range cfg.keys {
		if k != "branches" && k != "paths" && k != "paths-ignore" {
			return fmt.Sprintf("push (with %s:; only branches: [main] is trusted)", k)
		}
	}
	b := cfg.get("branches")
	var branches []*node
	switch {
	case b == nil:
		return "push (to any branch; restrict it with branches: [main])"
	case b.kind == scalarNode:
		branches = []*node{b}
	case b.kind == seqNode:
		branches = b.items
	}
	if len(branches) == 0 {
		return "push (with an empty branches: filter)"
	}
	for _, it := range branches {
		if it.kind != scalarNode || it.value != "main" {
			return fmt.Sprintf("push (to branch pattern %q; only main is trusted)", it.value)
		}
	}
	return ""
}

func classifyRunsOn(n *node) (hosted bool, desc, why string) {
	switch n.kind {
	case scalarNode:
		desc = n.value
		if strings.Contains(n.value, "${{") {
			return false, desc, fmt.Sprintf("runs on the expression %q, which cannot be shown to be GitHub-hosted", n.value)
		}
		if hostedLabel.MatchString(n.value) {
			return true, desc, ""
		}
		return false, desc, fmt.Sprintf("runs on %q, not a GitHub-hosted image", n.value)
	case seqNode:
		var labels []string
		for _, it := range n.items {
			labels = append(labels, it.value)
		}
		desc = "[" + strings.Join(labels, ", ") + "]"
		if len(labels) == 0 {
			return false, desc, "has an empty runs-on"
		}
		for _, it := range n.items {
			if it.kind != scalarNode || strings.Contains(it.value, "${{") || !hostedLabel.MatchString(it.value) {
				return false, desc, fmt.Sprintf("runs on %s (self-hosted or not provably GitHub-hosted)", desc)
			}
		}
		return true, desc, ""
	case mapNode:
		return false, "runner group", "runs on a runner group or label set (runs-on: group/labels), which counts as self-hosted"
	}
	return false, "", "has an empty runs-on"
}
