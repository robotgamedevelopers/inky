package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseLoraNameTakesBothNamings(t *testing.T) {
	for _, c := range []struct {
		name string
		l, p int
		b    bool
	}{
		{"base_model.model.model.llm.layers.3.attn.wq_du.lora_A.weight", 3, 0, false},
		{"base_model.model.model.llm.layers.23.attn.wo_ud.lora_B.weight", 23, 3, true},
		{"base_model.model.model.language_model.layers.7.self_attn.v_proj.linear.lora_B.weight", 7, 2, true},
		{"base_model.model.model.language_model.layers.0.self_attn.k_proj.linear.lora_A.weight", 0, 1, false},
	} {
		l, p, b, ok := parseLoraName(c.name)
		if !ok || l != c.l || p != c.p || b != c.b {
			t.Fatalf("%s: got %d %d %v %v", c.name, l, p, b, ok)
		}
	}
	for _, n := range []string{"base_model.model.model.llm.layers.0.attn.gate_attn.lora_A.weight", "model.llm.layers.0.attn.wq_du.weight"} {
		if _, _, _, ok := parseLoraName(n); ok {
			t.Fatalf("%s must not map", n)
		}
	}
}

func TestParseLoraConfigScaleAndRefusals(t *testing.T) {
	r, alpha, scale, err := parseLoraConfig([]byte(`{"peft_type":"LORA","r":32,"lora_alpha":64,"bias":"none","rank_pattern":{},"layers_to_transform":null}`))
	if err != nil || r != 32 || alpha != 64 || scale != 2 {
		t.Fatalf("got %d %g %g %v", r, alpha, scale, err)
	}
	for _, bad := range []string{`{"r":32,"lora_alpha":64,"use_dora":true}`, `{"r":64,"lora_alpha":64}`, `{"r":32,"lora_alpha":64,"bias":"all"}`, `{"r":32}`} {
		if _, _, _, err := parseLoraConfig([]byte(bad)); err == nil {
			t.Fatalf("%s must be refused", bad)
		}
	}
}

// writeLoraAdapter writes a native-name adapter for `layers` layers of widths (e, q, kv) at rank r.
func writeLoraAdapter(t *testing.T, dir string, layers, e, q, kv, r int, amp float32) {
	t.Helper()
	hdr := map[string]any{}
	var data []byte
	names := []string{"wq_du", "wk_dv", "wv_dv", "wo_ud"}
	seed := uint32(1)
	next := func() float32 {
		seed = seed*1664525 + 1013904223
		return (float32(seed>>8)/float32(1<<24)*2 - 1) * amp
	}
	for l := 0; l < layers; l++ {
		for p := range loraProjs {
			k, out := loraProjs[p].dims(e, q, kv)
			for _, ab := range []struct {
				s     string
				shape []int
			}{{"A", []int{r, k}}, {"B", []int{out, r}}} {
				a := len(data)
				for i := 0; i < ab.shape[0]*ab.shape[1]; i++ {
					data = binary.LittleEndian.AppendUint32(data, math.Float32bits(next()))
				}
				hdr[fmt.Sprintf("base_model.model.model.llm.layers.%d.attn.%s.lora_%s.weight", l, names[p], ab.s)] =
					map[string]any{"dtype": "F32", "shape": ab.shape, "data_offsets": []int{a, len(data)}}
			}
		}
	}
	hj, _ := json.Marshal(hdr)
	raw := binary.LittleEndian.AppendUint64(nil, uint64(len(hj)))
	raw = append(append(raw, hj...), data...)
	if err := os.WriteFile(filepath.Join(dir, "adapter_model.safetensors"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf(`{"peft_type":"LORA","r":%d,"lora_alpha":%d,"bias":"none"}`, r, 2*r)
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestLoraCheckAndMergeOnASmallModel(t *testing.T) {
	const layers, e, q, kv, r = 2, 64, 96, 32, 4
	dir := localTestDir(t)
	base := filepath.Join(dir, "base.gguf")
	var ts []tensorInfo
	ts = append(ts, tensorInfo{Name: "output_norm.weight", Dims: []uint64{e}, Type: tF32})
	for l := 0; l < layers; l++ {
		for p := range loraProjs {
			k, out := loraProjs[p].dims(e, q, kv)
			ts = append(ts, tensorInfo{Name: fmt.Sprintf("blk.%d.%s.weight", l, loraProjs[p].gguf), Dims: []uint64{uint64(k), uint64(out)}, Type: tQ8_0})
		}
	}
	writeTestGGUF(t, base, 0, nil, ts, 0.5)
	ad := filepath.Join(dir, "adapter")
	if err := os.MkdirAll(ad, 0o700); err != nil {
		t.Fatal(err)
	}
	writeLoraAdapter(t, ad, layers, e, q, kv, r, 0.3)
	if err := loraCheck(base, ad, ""); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "merged.gguf")
	if err := loraMerge(base, ad, out); err != nil {
		t.Fatal(err)
	}
	a, err := loadLora(ad, layers, e, q, kv)
	if err != nil {
		t.Fatal(err)
	}
	g, err := openGGUF(out)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	for l := 0; l < layers; l++ {
		for p := range loraProjs {
			m := a.mats[[2]int{l, p}]
			ti, ok := g.tensor(fmt.Sprintf("blk.%d.%s.weight", l, loraProjs[p].gguf))
			if !ok || ti.Type != tQ8_0 {
				t.Fatalf("layer %d proj %d: missing or not Q8_0", l, p)
			}
			w, err := dequantTensor(g, ti)
			if err != nil {
				t.Fatal(err)
			}
			for o := 0; o < m.out; o++ {
				for c := 0; c < m.k; c++ {
					var d float64
					for i := 0; i < r; i++ {
						d += float64(m.b[o*r+i]) * float64(m.a[i*m.k+c])
					}
					want := 0.5 + 2*d
					if got := float64(w[o*m.k+c]); math.Abs(got-want) > 0.02 {
						t.Fatalf("layer %d proj %d [%d,%d]: merged %g, want %g", l, p, o, c, got, want)
					}
				}
			}
		}
	}
	if _, ok := g.tensor("output_norm.weight"); !ok {
		t.Fatal("untouched tensor not copied")
	}
	// a model the adapter does not fit is refused
	writeLoraAdapter(t, ad, layers, e, q, kv/2, r, 0.3)
	if err := loraCheck(base, ad, ""); err == nil || !strings.Contains(err.Error(), "shape") {
		t.Fatalf("expected a shape refusal, got %v", err)
	}
}

func TestMergeRowsStatsSeeTheUpdate(t *testing.T) {
	// an update far above a Q8_0 step is carried whole; a zero update changes nothing
	k := 64
	m := &loraMat{k: k, out: 2, a: make([]float32, 2*k), b: []float32{1, 0, 0, 1}}
	for c := 0; c < k; c++ {
		m.a[c], m.a[k+c] = float32(c%7)-3, float32(c%5)-2
	}
	w := make([]float32, 2*k)
	for i := range w {
		w[i] = float32(i%11) * 0.1
	}
	q8 := make([]byte, 2*k/32*34)
	st, err := mergeRows(w, m, 2, 1, 0, 2, q8)
	if err != nil {
		t.Fatal(err)
	}
	if g := st.q8.gain(st.dd); math.Abs(g-1) > 0.02 || st.changedQ8 == 0 {
		t.Fatalf("large update: gain %g changed %d", g, st.changedQ8)
	}
	st, _ = mergeRows(w, m, 2, 0, 0, 2, q8)
	if st.changedQ8 != 0 || st.changedBF16 != 0 {
		t.Fatalf("zero update changed %d / %d weights", st.changedQ8, st.changedBF16)
	}
}
