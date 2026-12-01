// reusereport: summarizes inky's per-request reuse records (response.reuse, written by `inky serve --record-dir`)
// over a benchmark window. Its output is numbers only: no card id, token or text is ever written.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

var recordFileName = regexp.MustCompile(`\.jsonl(\.[0-9]+)?$`)

// recordFiles lists the record files under path: the path itself when it is a regular file, else the directory's
// regular *.jsonl and *.jsonl.N files (symlinks are never followed), in name order.
func recordFiles(path string) ([]string, error) {
	st, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if st.Mode().IsRegular() {
		return []string{path}, nil
	}
	if !st.IsDir() {
		return nil, fmt.Errorf("--records must be a regular file or a directory")
	}
	des, err := os.ReadDir(path)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, de := range des {
		if de.Type().IsRegular() && recordFileName.MatchString(de.Name()) {
			out = append(out, filepath.Join(path, de.Name()))
		}
	}
	sort.Strings(out)
	return out, nil
}

func readIDs(path string) (map[string]bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	ids := map[string]bool{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1<<20)
	for sc.Scan() {
		if id := strings.TrimSpace(sc.Text()); id != "" {
			ids[id] = true
		}
	}
	return ids, sc.Err()
}

// writeNew writes a file that must not exist yet, mode 0600.
func writeNew(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func runCLI(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("reusereport", flag.ContinueOnError)
	fs.SetOutput(stderr)
	records := fs.String("records", "", "record directory (*.jsonl, *.jsonl.N) or one record file")
	since := fs.Int64("since-ms", 0, "window start, recorded_at_ms (inclusive)")
	until := fs.Int64("until-ms", 0, "window end, recorded_at_ms (exclusive; 0 = none)")
	prefix := fs.String("id-prefix", "", "link only card ids starting with this prefix")
	idsFile := fs.String("ids-file", "", "link only card ids listed in this file (one per line)")
	outJSON := fs.String("out-json", "", "write the JSON report here (must not exist); default stdout")
	outTSV := fs.String("out-tsv", "", "write the TSV summary here (must not exist)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *records == "" || fs.NArg() > 0 {
		fmt.Fprintln(stderr, "reusereport: --records is required, and takes no positional arguments")
		return 2
	}
	if *since < 0 || *until < 0 || (*until != 0 && *until <= *since) {
		fmt.Fprintln(stderr, "reusereport: --until-ms must be after --since-ms")
		return 2
	}
	f := Filter{SinceMs: *since, UntilMs: *until, IDPrefix: *prefix}
	if *idsFile != "" {
		ids, err := readIDs(*idsFile)
		if err != nil {
			fmt.Fprintln(stderr, "reusereport: --ids-file:", err)
			return 1
		}
		f.IDs = ids
	}
	files, err := recordFiles(*records)
	if err != nil {
		fmt.Fprintln(stderr, "reusereport:", err)
		return 1
	}
	c := NewCollector(f)
	for _, p := range files {
		fh, err := os.Open(p)
		if err != nil {
			fmt.Fprintln(stderr, "reusereport:", err)
			return 1
		}
		err = c.Read(fh)
		fh.Close()
		if err != nil {
			fmt.Fprintln(stderr, "reusereport:", err)
			return 1
		}
	}
	rep := c.Report()
	js, _ := json.MarshalIndent(rep, "", "  ")
	js = append(js, '\n')
	if *outJSON == "" {
		stdout.Write(js)
	} else if err := writeNew(*outJSON, js); err != nil {
		fmt.Fprintln(stderr, "reusereport:", err)
		return 1
	}
	if *outTSV != "" {
		if err := writeNew(*outTSV, []byte(rep.TSV())); err != nil {
			fmt.Fprintln(stderr, "reusereport:", err)
			return 1
		}
	}
	return 0
}

func main() { os.Exit(runCLI(os.Args[1:], os.Stdout, os.Stderr)) }
