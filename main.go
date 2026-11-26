// Command qwenputer-recall runs the MQAR (Multi-Query Associative Recall)
// benchmark against a local GGUF model using golem/engine.
package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/engine"
)

type kvPair struct {
	key string
	val string
}

var fillerSentences = []string{
	"The archive stores historical records in chronological order across multiple vaults.",
	"Engineers review system logs every morning to verify nominal operating conditions.",
	"Coastal weather stations report steady barometric pressure throughout the afternoon.",
	"Library catalogs index manuscripts by author, publication year, and subject heading.",
	"Regional rail schedules adjust slightly during the winter maintenance window.",
	"Botanical gardens maintain detailed inventories of temperate and tropical specimens.",
}

func randCode(rng *rand.Rand, prefix string, n int) string {
	const chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
	var b strings.Builder
	b.WriteString(prefix)
	for i := 0; i < n; i++ {
		b.WriteByte(chars[rng.Intn(len(chars))])
	}
	return b.String()
}

func buildMQARPrompt(rng *rand.Rand, vocab engine.Vocabulary, numPairs, numQueries, targetTokens int) (string, []kvPair) {
	pairs := make([]kvPair, numPairs)
	seen := make(map[string]bool, numPairs)
	for i := 0; i < numPairs; i++ {
		var k string
		for {
			k = randCode(rng, "K", 4)
			if !seen[k] {
				seen[k] = true
				break
			}
		}
		pairs[i] = kvPair{key: k, val: randCode(rng, "V", 4)}
	}

	// Pick queries from the pairs.
	perm := rng.Perm(numPairs)
	if numQueries > numPairs {
		numQueries = numPairs
	}
	queries := make([]kvPair, numQueries)
	for i := 0; i < numQueries; i++ {
		queries[i] = pairs[perm[i]]
	}

	var header strings.Builder
	header.WriteString("<|im_start|>user\nBelow are key-value pairs interspersed with notes. Memorize all key-value pairs.\n\n")

	var footer strings.Builder
	footer.WriteString("\nNow output ONLY the value for each requested key, one per line, in the exact format KEY: VALUE.\n")
	for _, q := range queries {
		footer.WriteString(q.key)
		footer.WriteString(": ?\n")
	}
	footer.WriteString("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

	// Estimate filler needed to reach targetTokens.
	baseToks := len(vocab.Encode(header.String()+footer.String(), false, true))
	var kvLines []string
	for _, p := range pairs {
		kvLines = append(kvLines, fmt.Sprintf("%s = %s", p.key, p.val))
	}
	kvToks := len(vocab.Encode(strings.Join(kvLines, "\n"), false, true))
	fillerToksPerLine := len(vocab.Encode(fillerSentences[0]+"\n", false, true))
	if fillerToksPerLine < 1 {
		fillerToksPerLine = 12
	}

	neededFiller := (targetTokens - baseToks - kvToks) / fillerToksPerLine
	if neededFiller < 0 {
		neededFiller = 0
	}

	var body strings.Builder
	// Spread KV pairs evenly among filler lines.
	totalLines := numPairs + neededFiller
	kvStep := 1
	if numPairs > 0 && totalLines > numPairs {
		kvStep = totalLines / numPairs
	}
	kvIdx := 0
	for line := 0; line < totalLines; line++ {
		if kvIdx < numPairs && (line%kvStep == 0 || totalLines-line <= numPairs-kvIdx) {
			body.WriteString(kvLines[kvIdx])
			body.WriteByte('\n')
			kvIdx++
		} else {
			body.WriteString(fillerSentences[rng.Intn(len(fillerSentences))])
			body.WriteByte('\n')
		}
	}

	return header.String() + body.String() + footer.String(), queries
}

func argmax(v []float32) int32 {
	b := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[b] {
			b = i
		}
	}
	return int32(b)
}

func generateGreedy(m *engine.Model, prompt string, maxNew int) (string, int, error) {
	m.Forward.Reset()
	toks := m.Vocab.Encode(prompt, false, true)
	if len(toks) >= m.SlotContext()-maxNew {
		return "", len(toks), fmt.Errorf("prompt too long (%d tokens) for context %d", len(toks), m.SlotContext())
	}

	logits := m.Forward.ForwardBatch(toks, 0)
	last := logits[len(logits)-1]

	var out strings.Builder
	pos := len(toks)
	for i := 0; i < maxNew; i++ {
		next := argmax(last)
		if m.Vocab.IsEOG(next) {
			break
		}
		out.WriteString(m.Vocab.Piece(next, false))
		last = m.Forward.ForwardBatch([]int32{next}, pos)[0]
		pos++
	}
	return out.String(), len(toks), nil
}

func scoreMQAR(output string, queries []kvPair) int {
	got := make(map[string]string, len(queries))
	for _, line := range strings.Split(output, "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.IndexByte(line, ':'); idx > 0 {
			k := strings.TrimSpace(line[:idx])
			v := strings.TrimSpace(line[idx+1:])
			got[k] = v
		}
	}
	hits := 0
	for _, q := range queries {
		if got[q.key] == q.val {
			hits++
		}
	}
	return hits
}

func main() {
	modelPath := flag.String("model", "models/Qwen3.5-9B-Q4_0.gguf", "path to GGUF model")
	ctxLen := flag.Int("ctx", 8192, "model context size")
	vulkan := flag.Bool("vulkan", true, "use Vulkan GPU")
	seed := flag.Int64("seed", 1, "random seed")
	samples := flag.Int("samples", 5, "samples per (kv_pairs, target_ctx) cell")
	queriesPerSample := flag.Int("queries", 8, "queries per sample")
	verbose := flag.Bool("v", false, "print first sample output")
	flag.Parse()

	m, err := engine.Open(*modelPath, *ctxLen)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open model: %v\n", err)
		os.Exit(1)
	}
	defer m.Close()

	if *vulkan {
		if err := m.UseVulkan(); err != nil {
			fmt.Fprintf(os.Stderr, "vulkan: %v\n", err)
			os.Exit(1)
		}
	}

	rng := rand.New(rand.NewSource(*seed))
	kvCounts := []int{16, 32, 64, 128}
	ctxTargets := []int{1024, 2048, 4096}

	fmt.Printf("MQAR benchmark: model=%s vulkan=%v samples=%d queries=%d\n", *modelPath, *vulkan, *samples, *queriesPerSample)
	fmt.Printf("%-8s %-10s %-10s %-10s %-10s\n", "KV_Pairs", "TargetCtx", "AvgToks", "Accuracy", "AvgTime")

	totalStart := time.Now()
	totalHits, totalQueries := 0, 0
	for _, nKV := range kvCounts {
		for _, tCtx := range ctxTargets {
			hits, possible, sumToks := 0, 0, 0
			cellStart := time.Now()
			for s := 0; s < *samples; s++ {
				prompt, queries := buildMQARPrompt(rng, m.Vocab, nKV, *queriesPerSample, tCtx)
				out, pToks, err := generateGreedy(m, prompt, *queriesPerSample*12+16)
				if err != nil {
					fmt.Fprintf(os.Stderr, "error: %v\n", err)
					os.Exit(1)
				}
				if *verbose && nKV == kvCounts[0] && tCtx == ctxTargets[0] && s == 0 {
					fmt.Printf("--- SAMPLE OUTPUT ---\n%s\n--- EXPECTED ---\n%v\n---\n", out, queries)
				}
				hits += scoreMQAR(out, queries)
				possible += len(queries)
				sumToks += pToks
			}
			totalHits += hits
			totalQueries += possible
			acc := 100.0 * float64(hits) / float64(possible)
			avgTime := time.Since(cellStart) / time.Duration(*samples)
			fmt.Printf("%-8d %-10d %-10d %6.1f%%    %s\n", nKV, tCtx, sumToks/(*samples), acc, avgTime.Round(time.Millisecond))
		}
	}
	fmt.Printf("\nOverall: %d/%d (%.1f%%) in %s\n", totalHits, totalQueries, 100.0*float64(totalHits)/float64(totalQueries), time.Since(totalStart).Round(time.Millisecond))
}
