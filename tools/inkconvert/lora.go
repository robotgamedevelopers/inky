package main

// A PEFT LoRA adapter on the attention projections (harness-hub/Inkling-2-Mini-pi-adapted: rank 32, alpha 64, q / k /
// v / o of all 24 layers) against a GGUF of the base model.
//
//	inkconvert lora-check -in MODEL.gguf -adapter DIR [-official model.safetensors]
//	    every adapter matrix mapped onto its GGUF tensor, shapes checked; with -official, the GGUF's attention rows
//	    compared with the official checkpoint's (orientation and row order: quantization noise, not a permutation).
//	inkconvert lora-merge -in MODEL.gguf -adapter DIR [-out MERGED.gguf]
//	    W' = W + (alpha/r) B A in fp32 on the GGUF's dequantized weights, q / k / v / o re-quantized to Q8_0, and a
//	    report of how much of the update the rounding keeps: the fraction of weights whose stored value changed and
//	    the share of the update's energy that survives, under Q8_0 and (for comparison) BF16. Without -out it only
//	    reports. The runtime alternative, which keeps the whole update, is inky's INK_LORA.
//
// The adapter is read as data: adapter_config.json and adapter_model.safetensors (either naming it ships).

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"sync"
)

const loraMaxRank = 32

// The four projections: PEFT module, official module, GGUF tensor, and (inputs, outputs) as a function of
// (hidden, q, kv) widths.
var loraProjs = []struct {
	peft, official, gguf string
	dims                 func(e, q, kv int) (int, int)
}{
	{"q_proj", "wq_du", "attn_q", func(e, q, kv int) (int, int) { return e, q }},
	{"k_proj", "wk_dv", "attn_k", func(e, q, kv int) (int, int) { return e, kv }},
	{"v_proj", "wv_dv", "attn_v", func(e, q, kv int) (int, int) { return e, kv }},
	{"o_proj", "wo_ud", "attn_output", func(e, q, kv int) (int, int) { return q, e }},
}

var (
	loraPeftRe     = regexp.MustCompile(`^base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj(?:\.linear)?\.lora_(A|B)\.weight$`)
	loraOfficialRe = regexp.MustCompile(`^base_model\.model\.(?:model\.)?llm\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wo_ud)\.lora_(A|B)\.weight$`)
)

// parseLoraName returns (layer, projection index, is B) of an adapter tensor name under either naming.
func parseLoraName(name string) (int, int, bool, bool) {
	if m := loraPeftRe.FindStringSubmatch(name); m != nil {
		l, _ := strconv.Atoi(m[1])
		p := map[string]int{"q": 0, "k": 1, "v": 2, "o": 3}[m[2]]
		return l, p, m[3] == "B", true
	}
	if m := loraOfficialRe.FindStringSubmatch(name); m != nil {
		l, _ := strconv.Atoi(m[1])
		p := map[string]int{"wq_du": 0, "wk_dv": 1, "wv_dv": 2, "wo_ud": 3}[m[2]]
		return l, p, m[3] == "B", true
	}
	return 0, 0, false, false
}

type loraMat struct {
	name   [2]string // A, B tensor names
	k, out int
	a, b   []float32 // a [r][k], b [out][r]
}

type loraAdapter struct {
	rank         int
	alpha, scale float64
	mats         map[[2]int]*loraMat // (layer, projection)
	layers       int
}

// parseLoraConfig returns (rank, alpha, scale) and refuses what a plain merge would get wrong.
func parseLoraConfig(text []byte) (int, float64, float64, error) {
	var c map[string]any
	if err := json.Unmarshal(text, &c); err != nil {
		return 0, 0, 0, fmt.Errorf("adapter_config.json: %w", err)
	}
	if p, ok := c["peft_type"].(string); ok && p != "LORA" {
		return 0, 0, 0, fmt.Errorf("peft_type %s, expected LORA", p)
	}
	r, ok1 := c["r"].(float64)
	alpha, ok2 := c["lora_alpha"].(float64)
	if !ok1 || !ok2 || r != math.Trunc(r) || r < 1 || r > loraMaxRank || !(alpha > 0) {
		return 0, 0, 0, fmt.Errorf("adapter_config.json: r %v and lora_alpha %v (r must be 1..%d)", c["r"], c["lora_alpha"], loraMaxRank)
	}
	for _, k := range []string{"use_dora", "fan_in_fan_out", "use_qalora", "lora_bias"} {
		if b, _ := c[k].(bool); b {
			return 0, 0, 0, fmt.Errorf("%s is set; only plain LoRA is supported", k)
		}
	}
	if b, ok := c["bias"].(string); ok && b != "none" {
		return 0, 0, 0, fmt.Errorf("bias %s; only none is supported", b)
	}
	for _, k := range []string{"rank_pattern", "alpha_pattern"} {
		if m, ok := c[k].(map[string]any); ok && len(m) > 0 {
			return 0, 0, 0, fmt.Errorf("%s is not empty", k)
		}
	}
	for _, k := range []string{"layers_to_transform", "modules_to_save", "layer_replication"} {
		if v, ok := c[k]; ok && v != nil {
			return 0, 0, 0, fmt.Errorf("%s is set; not supported", k)
		}
	}
	scale := alpha / r
	if b, _ := c["use_rslora"].(bool); b {
		scale = alpha / math.Sqrt(r)
	}
	return int(r), alpha, scale, nil
}

func (s *safetensors) floats(name string) ([]float32, error) {
	t := s.tensors[name]
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	var w int64
	switch t.DType {
	case "F32":
		w = 4
	case "BF16", "F16":
		w = 2
	default:
		return nil, fmt.Errorf("%s: dtype %s", name, t.DType)
	}
	b, err := s.read(name, 0, int64(n)*w)
	if err != nil {
		return nil, err
	}
	out := make([]float32, n)
	for i := range out {
		switch t.DType {
		case "F32":
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		case "BF16":
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
		default:
			out[i] = f16(binary.LittleEndian.Uint16(b[2*i:]))
		}
		if math.IsNaN(float64(out[i])) || math.IsInf(float64(out[i]), 0) {
			return nil, fmt.Errorf("%s: non-finite value at %d", name, i)
		}
	}
	return out, nil
}

// loadLora reads an adapter directory (or its .safetensors file, config beside it) for a model of the given widths.
func loadLora(path string, layers, e, q, kv int) (*loraAdapter, error) {
	dir, st := path, filepath.Join(path, "adapter_model.safetensors")
	if fi, err := os.Stat(path); err == nil && !fi.IsDir() {
		dir, st = filepath.Dir(path), path
	}
	cfg, err := os.ReadFile(filepath.Join(dir, "adapter_config.json"))
	if err != nil {
		return nil, err
	}
	r, alpha, scale, err := parseLoraConfig(cfg)
	if err != nil {
		return nil, err
	}
	s, err := openSafetensors(st)
	if err != nil {
		return nil, err
	}
	defer s.Close()
	ad := &loraAdapter{rank: r, alpha: alpha, scale: scale, mats: map[[2]int]*loraMat{}, layers: layers}
	names := make([]string, 0, len(s.tensors))
	for n := range s.tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		l, p, isB, ok := parseLoraName(n)
		if !ok {
			return nil, fmt.Errorf("tensor %s is not a q/k/v/o attention LoRA matrix", n)
		}
		if l >= layers {
			return nil, fmt.Errorf("%s: layer %d of a %d-layer model", n, l, layers)
		}
		k, out := loraProjs[p].dims(e, q, kv)
		want := []int{r, k}
		if isB {
			want = []int{out, r}
		}
		if fmt.Sprint(s.tensors[n].Shape) != fmt.Sprint(want) {
			return nil, fmt.Errorf("%s: shape %v, blk.%d.%s needs %v", n, s.tensors[n].Shape, l, loraProjs[p].gguf, want)
		}
		v, err := s.floats(n)
		if err != nil {
			return nil, err
		}
		m := ad.mats[[2]int{l, p}]
		if m == nil {
			m = &loraMat{k: k, out: out}
			ad.mats[[2]int{l, p}] = m
		}
		i := 0
		if isB {
			i = 1
		}
		if m.name[i] != "" {
			return nil, fmt.Errorf("%s and %s are the same matrix", n, m.name[i])
		}
		m.name[i] = n
		if isB {
			m.b = v
		} else {
			m.a = v
		}
	}
	for l := 0; l < layers; l++ {
		for p := range loraProjs {
			m := ad.mats[[2]int{l, p}]
			if m == nil || m.a == nil || m.b == nil {
				return nil, fmt.Errorf("no complete update for blk.%d.%s", l, loraProjs[p].gguf)
			}
		}
	}
	return ad, nil
}

// modelWidths reads (layers, hidden, q, kv) from the GGUF's layer-0 attention tensors.
func modelWidths(g *gguf) (int, int, int, int, error) {
	layers := 0
	for {
		if _, ok := g.tensor(fmt.Sprintf("blk.%d.attn_q.weight", layers)); !ok {
			break
		}
		layers++
	}
	q, ok1 := g.tensor("blk.0.attn_q.weight")
	k, ok2 := g.tensor("blk.0.attn_k.weight")
	if layers == 0 || !ok1 || !ok2 || len(q.Dims) != 2 || len(k.Dims) != 2 {
		return 0, 0, 0, 0, fmt.Errorf("no blk.N.attn_q / attn_k tensors")
	}
	return layers, int(q.Dims[0]), int(q.Dims[1]), int(k.Dims[1]), nil
}

func ggufTypeName(t uint32) string {
	names := map[uint32]string{tF32: "F32", tF16: "F16", tBF16: "BF16", tQ8_0: "Q8_0", tQ4_K: "Q4_K", tQ6_K: "Q6_K", tQ5_0: "Q5_0", tQ3_K: "Q3_K", tQ2_K: "Q2_K"}
	if n, ok := names[t]; ok {
		return n
	}
	return strconv.Itoa(int(t))
}

// dequantTensor returns a 2-D GGUF tensor as rows x rowLen floats.
func dequantTensor(g *gguf, t tensorInfo) ([]float32, error) {
	rows, k := t.nRows(), t.rowLen()
	raw, err := g.readRows(t, 0, rows)
	if err != nil {
		return nil, err
	}
	out := make([]float32, rows*k)
	rb := t.rowBytes()
	for r := 0; r < rows; r++ {
		var v []float32
		switch t.Type {
		case tF32:
			v = make([]float32, k)
			for i := range v {
				v[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[r*rb+4*i:]))
			}
		case tBF16:
			v = make([]float32, k)
			for i := range v {
				v[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[r*rb+2*i:])) << 16)
			}
		default:
			if v, err = dequantAnyRow(t.Type, raw[r*rb:(r+1)*rb], k); err != nil {
				return nil, fmt.Errorf("%s: %w", t.Name, err)
			}
		}
		copy(out[r*k:], v)
	}
	return out, nil
}

func loraCheck(ggufPath, adapterPath, officialPath string) error {
	if ggufPath == "" || adapterPath == "" {
		return fmt.Errorf("lora-check needs -in and -adapter")
	}
	g, err := openGGUF(ggufPath)
	if err != nil {
		return err
	}
	defer g.Close()
	layers, e, q, kv, err := modelWidths(g)
	if err != nil {
		return err
	}
	ad, err := loadLora(adapterPath, layers, e, q, kv)
	if err != nil {
		return err
	}
	fmt.Printf("adapter: rank %d, alpha %g, scale %g; model: %d layers, hidden %d, q %d, kv %d\n", ad.rank, ad.alpha, ad.scale, layers, e, q, kv)
	fmt.Printf("%-5s %-4s %-12s %-12s %-26s %-14s %s\n", "layer", "proj", "lora_A", "lora_B", "GGUF tensor", "GGUF [in,out]", "type")
	bad := 0
	for l := 0; l < layers; l++ {
		for p, pr := range loraProjs {
			m := ad.mats[[2]int{l, p}]
			name := fmt.Sprintf("blk.%d.%s.weight", l, pr.gguf)
			t, ok := g.tensor(name)
			status := ""
			if !ok || len(t.Dims) != 2 || int(t.Dims[0]) != m.k || int(t.Dims[1]) != m.out {
				status = "  MISMATCH"
				bad++
			}
			fmt.Printf("%-5d %-4s %-12s %-12s %-26s %-14s %s%s\n", l, pr.peft[:1], fmt.Sprintf("[%d,%d]", ad.rank, m.k), fmt.Sprintf("[%d,%d]", m.out, ad.rank),
				name, fmt.Sprint(t.Dims), ggufTypeName(t.Type), status)
		}
	}
	fmt.Printf("%d matrices (%d tensors) mapped, %d mismatched\n", len(ad.mats), 2*len(ad.mats), bad)
	if officialPath != "" {
		if err := compareOfficial(g, officialPath); err != nil {
			return err
		}
	}
	if bad > 0 {
		return fmt.Errorf("%d adapter matrices do not match the GGUF", bad)
	}
	return nil
}

// compareOfficial compares every official attention matrix in the file with the GGUF's dequantized tensor, row for
// row, and with the GGUF's rows shifted by one (what a row permutation would look like).
func compareOfficial(g *gguf, path string) error {
	s, err := openSafetensors(path)
	if err != nil {
		return err
	}
	defer s.Close()
	re := regexp.MustCompile(`^model\.llm\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wo_ud)\.weight$`)
	names := []string{}
	for n := range s.tensors {
		if re.MatchString(n) {
			names = append(names, n)
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		return fmt.Errorf("%s: no official attention q/k/v/o weights", path)
	}
	fmt.Printf("official checkpoint vs GGUF (relative error ||gguf-official||/||official||; shifted = GGUF rows moved by one):\n")
	for _, n := range names {
		m := re.FindStringSubmatch(n)
		l, _ := strconv.Atoi(m[1])
		p := map[string]int{"wq_du": 0, "wk_dv": 1, "wv_dv": 2, "wo_ud": 3}[m[2]]
		t, ok := g.tensor(fmt.Sprintf("blk.%d.%s.weight", l, loraProjs[p].gguf))
		if !ok {
			return fmt.Errorf("%s: no GGUF tensor", n)
		}
		ot := s.tensors[n]
		if len(ot.Shape) != 2 || ot.Shape[0] != t.nRows() || ot.Shape[1] != t.rowLen() {
			fmt.Printf("  %-34s shape %v vs GGUF rows %d x %d  MISMATCH\n", n, ot.Shape, t.nRows(), t.rowLen())
			continue
		}
		off, err := s.floats(n)
		if err != nil {
			return err
		}
		w, err := dequantTensor(g, t)
		if err != nil {
			return err
		}
		rel, _, err := relErr(w, off)
		if err != nil {
			return err
		}
		k := t.rowLen()
		shifted, _, _ := relErr(w[k:], off[:len(off)-k])
		fmt.Printf("  %-34s %-26s %s  rel %.4f  shifted %.4f\n", n, t.Name, ggufTypeName(t.Type), rel, shifted)
	}
	return nil
}

// loraStats accumulates how much of an update survives storage.
type loraStats struct {
	n, changedQ8, changedBF16 int64
	dd, ww                    float64 // ||delta||^2, ||W||^2
	q8, bf16                  realized
}

// realized compares the change storage actually makes (stored(W + delta) - stored(W)) with the update delta.
type realized struct {
	rd, rr float64 // <realized, delta>, ||realized||^2
}

func (a *realized) add(b realized) { a.rd += b.rd; a.rr += b.rr }

// gain is <realized, delta> / ||delta||^2: the share of the update the stored change carries (1 = all of it).
func (r realized) gain(dd float64) float64 { return r.rd / dd }

// noise is ||realized - gain * delta|| / ||delta||: what storage adds that is not the update, in units of the update.
func (r realized) noise(dd float64) float64 {
	g := r.rd / dd
	return math.Sqrt(math.Max(0, r.rr-2*g*r.rd+g*g*dd) / dd)
}

func (a *loraStats) add(b loraStats) {
	a.n += b.n
	a.changedQ8 += b.changedQ8
	a.changedBF16 += b.changedBF16
	a.dd += b.dd
	a.ww += b.ww
	a.q8.add(b.q8)
	a.bf16.add(b.bf16)
}

func bf16round(x float32) float32 {
	u := math.Float32bits(x)
	u += 0x7FFF + (u>>16)&1
	return math.Float32frombits(u &^ 0xFFFF)
}

// mergeRows merges rows [r0, r1) of one matrix: w (rows x k) += scale * B A, returns the Q8_0 rows and the stats.
func mergeRows(w []float32, m *loraMat, rank int, scale float64, r0, r1 int, q8 []byte) (loraStats, error) {
	k := m.k
	var st loraStats
	merged := make([]float32, k)
	for r := r0; r < r1; r++ {
		row := w[r*k : (r+1)*k]
		for c := 0; c < k; c++ {
			var d float64
			for i := 0; i < rank; i++ {
				d += float64(m.b[r*rank+i]) * float64(m.a[i*k+c])
			}
			merged[c] = row[c] + float32(scale*d)
		}
		base, err := quantizeQ8_0(row, k)
		if err != nil {
			return st, err
		}
		mq, err := quantizeQ8_0(merged, k)
		if err != nil {
			return st, err
		}
		copy(q8[(r-r0)*len(mq):], mq)
		bd, _ := dequantRow(tQ8_0, base, k, 1)
		md, _ := dequantRow(tQ8_0, mq, k, 1)
		for c := 0; c < k; c++ {
			delta := float64(merged[c]) - float64(row[c])
			st.n++
			st.dd += delta * delta
			st.ww += float64(row[c]) * float64(row[c])
			if bd[c] != md[c] {
				st.changedQ8++
			}
			rq := float64(md[c] - bd[c])
			st.q8.rd += rq * delta
			st.q8.rr += rq * rq
			b0, b1 := bf16round(row[c]), bf16round(merged[c])
			if b0 != b1 {
				st.changedBF16++
			}
			rb := float64(b1 - b0)
			st.bf16.rd += rb * delta
			st.bf16.rr += rb * rb
		}
	}
	return st, nil
}

func loraMerge(ggufPath, adapterPath, outPath string) error {
	if ggufPath == "" || adapterPath == "" {
		return fmt.Errorf("lora-merge needs -in and -adapter")
	}
	in, err := openGGUF(ggufPath)
	if err != nil {
		return err
	}
	defer in.Close()
	layers, e, q, kv, err := modelWidths(in)
	if err != nil {
		return err
	}
	ad, err := loadLora(adapterPath, layers, e, q, kv)
	if err != nil {
		return err
	}
	// which GGUF tensor gets which update
	target := map[string][2]int{}
	for l := 0; l < layers; l++ {
		for p, pr := range loraProjs {
			target[fmt.Sprintf("blk.%d.%s.weight", l, pr.gguf)] = [2]int{l, p}
		}
	}
	infos := make([]tensorInfo, len(in.tensors))
	for i, t := range in.tensors {
		infos[i] = t
		if lp, ok := target[t.Name]; ok {
			m := ad.mats[lp]
			if len(t.Dims) != 2 || int(t.Dims[0]) != m.k || int(t.Dims[1]) != m.out {
				return fmt.Errorf("%s: dims %v, the adapter's update is %d x %d", t.Name, t.Dims, m.k, m.out)
			}
			if m.k%32 != 0 {
				return fmt.Errorf("%s: row length %d is not a multiple of 32", t.Name, m.k)
			}
			infos[i] = tensorInfo{Name: t.Name, Dims: t.Dims, Type: tQ8_0}
		}
	}
	var w *ggufWriter
	if outPath != "" {
		note := fmt.Sprintf("lora-merge: %s merged in fp32 (rank %d, scale %g) into attention q/k/v/o, re-quantized to Q8_0", filepath.Base(adapterPath), ad.rank, ad.scale)
		kvRaw := appendKVString(append([]byte(nil), in.kvRaw...), conversionKey, note)
		if w, err = createGGUF(outPath, in.nKV+1, kvRaw, infos, in.f); err != nil {
			return err
		}
		defer w.discard()
	}
	var total loraStats
	perProj := make([]loraStats, len(loraProjs))
	workers := max(1, runtime.GOMAXPROCS(0))
	fmt.Printf("changed: weights whose stored value moves; gain: <realized, dW>/|dW|^2 (1 = the whole update); noise: |realized - gain dW|/|dW|\n")
	fmt.Printf("%-26s %-5s %9s | %8s %6s %6s | %8s %6s %6s\n", "tensor", "from", "|dW|/|W|", "Q8_0 chg", "gain", "noise", "BF16 chg", "gain", "noise")
	for i, t := range in.tensors {
		lp, merge := target[t.Name]
		if !merge {
			if w != nil {
				if _, err := w.beginTensor(t.Name); err != nil {
					return err
				}
				if err := in.copyTensor(w, t); err != nil {
					return err
				}
			}
			continue
		}
		m := ad.mats[lp]
		base, err := dequantTensor(in, t)
		if err != nil {
			return err
		}
		rows, rb := m.out, infos[i].rowBytes()
		q8 := make([]byte, rows*rb)
		var wg sync.WaitGroup
		stats := make([]loraStats, workers)
		errs := make([]error, workers)
		chunk := (rows + workers - 1) / workers
		for wi := 0; wi < workers; wi++ {
			r0, r1 := wi*chunk, min(rows, (wi+1)*chunk)
			if r0 >= r1 {
				continue
			}
			wg.Add(1)
			go func(wi, r0, r1 int) {
				defer wg.Done()
				stats[wi], errs[wi] = mergeRows(base, m, ad.rank, ad.scale, r0, r1, q8[r0*rb:r1*rb])
			}(wi, r0, r1)
		}
		wg.Wait()
		var st loraStats
		for wi := range stats {
			if errs[wi] != nil {
				return fmt.Errorf("%s: %w", t.Name, errs[wi])
			}
			st.add(stats[wi])
		}
		total.add(st)
		perProj[lp[1]].add(st)
		fmt.Printf("%-26s %-5s %9.5f | %7.1f%% %6.3f %6.2f | %7.1f%% %6.3f %6.2f\n", t.Name, ggufTypeName(t.Type), math.Sqrt(st.dd/st.ww),
			100*float64(st.changedQ8)/float64(st.n), st.q8.gain(st.dd), st.q8.noise(st.dd),
			100*float64(st.changedBF16)/float64(st.n), st.bf16.gain(st.dd), st.bf16.noise(st.dd))
		if w != nil {
			if _, err := w.beginTensor(t.Name); err != nil {
				return err
			}
			if _, err := w.Write(q8); err != nil {
				return err
			}
		}
	}
	fmt.Println("per projection, all layers:")
	for p, st := range perProj {
		fmt.Printf("  %-6s |dW|/|W| %.5f  Q8_0: changed %.1f%% gain %.3f noise %.2f  BF16: changed %.1f%% gain %.3f noise %.2f\n", loraProjs[p].peft, math.Sqrt(st.dd/st.ww),
			100*float64(st.changedQ8)/float64(st.n), st.q8.gain(st.dd), st.q8.noise(st.dd), 100*float64(st.changedBF16)/float64(st.n), st.bf16.gain(st.dd), st.bf16.noise(st.dd))
	}
	fmt.Printf("all %d attention weights, |dW|/|W| %.5f: Q8_0 changed %.1f%%, gain %.3f, noise %.2f x |dW|; BF16 changed %.1f%%, gain %.3f, noise %.2f x |dW|\n",
		total.n, math.Sqrt(total.dd/total.ww), 100*float64(total.changedQ8)/float64(total.n), total.q8.gain(total.dd), total.q8.noise(total.dd),
		100*float64(total.changedBF16)/float64(total.n), total.bf16.gain(total.dd), total.bf16.noise(total.dd))
	if w != nil {
		if err := w.publish(); err != nil {
			return err
		}
		log.Printf("wrote %s", outPath)
	}
	return nil
}
