// qwenputer-recall is a Multi-Query Associative Recall (MQAR) benchmark.
//
// For each (context length, number of key-value pairs) cell it builds a prompt
// holding the pairs scattered through filler text, asks for the values of
// several keys, decodes greedily, and scores exact-match recall.
package main

import (
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/chat"
	"github.com/ThiraSoft/golem/engine"
)

const (
	cpuWidth    = 32  // prompt batch width on the processor
	deviceWidth = 512 // prompt batch width when blocks are on a card
	maxAnswer   = 96  // decode budget per prompt
)

var fillers = []string{
	"The weather report mentioned light clouds over the hills.",
	"A train left the station a few minutes after noon.",
	"Someone in the library was reading about old maps.",
	"The garden needed water after a long dry week.",
	"Coffee was served in the hall before the meeting began.",
	"Birds gathered on the wire as the evening cooled.",
	"The committee postponed its decision until next month.",
	"A small boat drifted slowly across the quiet lake.",
}

type pair struct{ key, value string }

func main() {
	model := flag.String("model", "models/Qwen3.5-9B-Q4_0.gguf", "path to GGUF model")
	ctx := flag.Int("ctx", 8192, "model context positions")
	vulkan := flag.Bool("vulkan", true, "run on a Vulkan device")
	ctxs := flag.String("ctxs", "128,256,512", "target prompt lengths in tokens")
	kvs := flag.String("kvs", "4,8,16", "number of key-value pairs")
	queries := flag.Int("queries", 4, "queries per prompt")
	updates := flag.Int("updates", 0, "number of times each key is overwritten")
	history := flag.Bool("history", false, "when -updates > 0, ask for the FIRST value instead of the latest")
	recallK := flag.Int("recallk", 0, "if > 0, measure QueryKCache(-1, nPos, K) recall@K on first decode step")
	samples := flag.Int("samples", 1, "samples per cell")
	verbose := flag.Bool("v", false, "verbose output")
	flag.Parse()

	ctxList, err := ints(*ctxs)
	check(err)
	kvList, err := ints(*kvs)
	check(err)

	start := time.Now()
	m, err := engine.Open(*model, *ctx)
	check(err)
	defer m.Close()
	m.SkipDraftBlock() // greedy one token at a time; no prediction block needed
	if *vulkan {
		check(m.UseVulkan())
	}
	head, blocks := m.Vulkan()
	width := cpuWidth
	if blocks {
		width = deviceWidth
	}
	if w, err := strconv.Atoi(os.Getenv("QR_WIDTH")); err == nil && w > 0 {
		width = w
	}
	fmt.Fprintf(os.Stderr, "%s: %s, %d blocks, vulkan head=%v blocks=%v, loaded in %s\n",
		*model, m.Name, m.Blocks, head, blocks, time.Since(start).Round(time.Millisecond))

	rng := rand.New(rand.NewPCG(42, 7))
	logits := make([]float32, m.Vocabulary)

	fmt.Printf("%-6s %-5s %-8s %-8s %-9s %-9s\n", "ctx", "kvs", "correct", "acc", "tokens", "time")
	totalOK, totalQ := 0, 0
	for _, c := range ctxList {
		for _, k := range kvList {
			nq := min(*queries, k)
			ok, total, toks := 0, 0, 0
			t0 := time.Now()
			for s := 0; s < *samples; s++ {
				pairs := makePairs(rng, k)
				records := make([]pair, 0, k*(1+*updates))
				records = append(records, pairs...)
				for u := 0; u < *updates; u++ {
					for i := range pairs {
						v := fmt.Sprintf("%04d", rng.IntN(10000))
						if !*history {
							pairs[i].value = v
						}
						records = append(records, pair{key: pairs[i].key, value: v})
					}
				}
				asked := rng.Perm(k)[:nq]
				ids, err := buildPrompt(m, records, pairs, asked, c)
				check(err)
				if len(ids)+maxAnswer >= *ctx {
					check(fmt.Errorf("prompt of %d tokens does not fit in -ctx %d", len(ids), *ctx))
				}
				toks += len(ids)
				answer, rHits, rTot := generate(m, ids, width, logits, max(maxAnswer, nq*10+16), *recallK, pairs, asked)
				if *recallK > 0 {
					fmt.Printf("  [recall@%d blk=-1] hits=%d/%d\n", *recallK, rHits, rTot)
				}
				got := parseAnswer(answer)
				for _, i := range asked {
					total++
					hit := got[pairs[i].key] == pairs[i].value
					if hit {
						ok++
					}
					if *verbose {
						fmt.Printf("  [ctx=%d kv=%d s=%d] %s want=%s got=%q %v\n",
							c, k, s, pairs[i].key, pairs[i].value, got[pairs[i].key], mark(hit))
					}
				}
				if *verbose {
					fmt.Printf("  answer: %q\n", strings.TrimSpace(answer))
				}
			}
			totalOK += ok
			totalQ += total
			fmt.Printf("%-6d %-5d %-8s %-8.1f %-9d %-9s\n", c, k,
				fmt.Sprintf("%d/%d", ok, total), 100*float64(ok)/float64(total),
				toks / *samples, time.Since(t0).Round(time.Millisecond))
		}
	}
	if totalQ > 0 {
		fmt.Printf("overall: %d/%d = %.1f%%\n", totalOK, totalQ, 100*float64(totalOK)/float64(totalQ))
	}
}

// makePairs returns k pairs with distinct uppercase keys and 4-digit values.
func makePairs(rng *rand.Rand, k int) []pair {
	seen := map[string]bool{}
	out := make([]pair, 0, k)
	for len(out) < k {
		b := make([]byte, 4)
		for i := range b {
			b[i] = byte('A' + rng.IntN(26))
		}
		key := string(b)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, pair{key, strconv.Itoa(1000 + rng.IntN(9000))})
	}
	return out
}

// buildPrompt interleaves pairs with filler until the rendered prompt reaches
// roughly target tokens, then renders it through the model's chat template.
func buildPrompt(m *engine.Model, records, pairs []pair, asked []int, target int) ([]int32, error) {
	var qs strings.Builder
	for _, i := range asked {
		fmt.Fprintf(&qs, "%s\n", pairs[i].key)
	}
	render := func(nFill int) ([]int32, error) {
		// Spread fillers evenly between the pairs, deterministically per nFill.
		r := rand.New(rand.NewPCG(uint64(nFill), 1))
		var body strings.Builder
		body.WriteString("Below is a document containing key-value records mixed with unrelated text. Memorize every record.\n\n")
		per := make([]int, len(records)+1)
		for i := 0; i < nFill; i++ {
			per[r.IntN(len(per))]++
		}
		for i := 0; i <= len(records); i++ {
			for j := 0; j < per[i]; j++ {
				body.WriteString(fillers[r.IntN(len(fillers))])
				body.WriteByte(' ')
			}
			if i < len(records) {
				fmt.Fprintf(&body, "\nRecord: key %s has value %s.\n", records[i].key, records[i].value)
			}
		}
		fmt.Fprintf(&body, "\n\nFor each of the following keys, give its value. Answer only with lines of the form KEY=VALUE, one per key, nothing else.\n%s", qs.String())
		text, err := m.Template.Render([]chat.Message{{Role: "user", Content: body.String()}},
			chat.Options{AddGenerationPrompt: true, EnableThinking: false})
		if err != nil {
			return nil, err
		}
		return m.Vocab.Encode(text, false, true), nil
	}
	ids, err := render(0)
	if err != nil || len(ids) >= target {
		return ids, err
	}
	// Grow filler count until the prompt reaches the target.
	best := ids
	for n := 1; n < 10000; n++ {
		next, err := render(n)
		if err != nil {
			return nil, err
		}
		if len(next) > target {
			break
		}
		best = next
	}
	return best, nil
}

// generate prefills the prompt from a fresh cache and decodes greedily.
func generate(m *engine.Model, ids []int32, width int, logits []float32, maxGen, recallK int, pairs []pair, asked []int) (string, int, int) {
	f := m.Forward
	f.Reset()
	var hidden []float32
	for at := 0; at < len(ids); at += width {
		to := min(at+width, len(ids))
		states := f.ForwardBatch(ids[at:to], at)
		hidden = states[len(states)-1]
	}
	var out strings.Builder
	pos := len(ids)
	rHits, rTot := 0, 0
	for i := 0; i < maxGen; i++ {
		f.Logits(hidden, logits)
		id := argmax(logits)
		if m.Vocab.IsEOG(id) {
			break
		}
		piece := m.Vocab.Piece(id, false)
		out.WriteString(piece)
		hidden = f.ForwardBatch([]int32{id}, pos)[0]
		if recallK > 0 && strings.Contains(piece, "=") {
			if qk, ok := any(f).(interface {
				QueryKCache(blockIdx, nPos, topK int) ([]int, []float32, error)
			}); ok {
				if idxs, _, err := qk.QueryKCache(-1, len(ids), recallK); err == nil {
					rTot++
					cur := out.String()
					hit := false
					for _, p := range idxs {
						lo, hi := max(0, p-6), min(len(ids), p+8)
						var snip strings.Builder
						for _, tid := range ids[lo:hi] {
							snip.WriteString(m.Vocab.Piece(tid, false))
						}
						s := snip.String()
						for _, qi := range asked {
							if strings.HasSuffix(cur, pairs[qi].key+"=") && strings.Contains(s, pairs[qi].key) && strings.Contains(s, pairs[qi].value) {
								hit = true
								break
							}
						}
						if hit {
							break
						}
					}
					if hit {
						rHits++
					}
				}
			}
		}
		pos++
	}
	return out.String(), rHits, rTot
}

func argmax(x []float32) int32 {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return int32(best)
}

// parseAnswer reads KEY=VALUE (or KEY: VALUE) lines, ignoring any think block.
func parseAnswer(s string) map[string]string {
	if i := strings.LastIndex(s, "</think>"); i >= 0 {
		s = s[i+len("</think>"):]
	}
	out := map[string]string{}
	for _, line := range strings.Split(s, "\n") {
		line = strings.Trim(strings.TrimSpace(line), "*`-")
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			k, v, ok = strings.Cut(line, ":")
		}
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.Trim(strings.TrimSpace(v), ".*`")
		if _, dup := out[k]; !dup {
			out[k] = v
		}
	}
	return out
}

func ints(s string) ([]int, error) {
	var out []int
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f == "" {
			continue
		}
		n, err := strconv.Atoi(f)
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("bad list value %q", f)
		}
		out = append(out, n)
	}
	return out, nil
}

func mark(ok bool) string {
	if ok {
		return "OK"
	}
	return "MISS"
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
