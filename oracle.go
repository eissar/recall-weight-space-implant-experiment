package main

// Spike: does any GQA head's top-K over the prompt cover ALL bindings of the
// queried key (the PROPOSAL.md gate)? Probed at two decode steps per key:
// "key"  = right after the last token of the key is emitted (Q looks up key)
// "eq"   = right after "=" is emitted (Q predicts the value)

import (
	"fmt"
	"sort"
	"strings"

	"github.com/ThiraSoft/golem/engine"
)

type perHeader interface {
	QueryKCachePerHead(nPos, topK int) ([][]int, error)
}

type probe struct {
	key   string
	stage string
	cov   []int // per head: bindings (0..n) with a top-K position inside their span
	n     int   // bindings for this key
	stale []int // per head: whether the latest binding is covered (index n-1) — kept as cov of last
	first []bool
	last  []bool
}

type oracle struct {
	nPos   int
	k      int
	spans  map[string][][2]int // key -> token spans [lo,hi) of each "key X has value V" record, in order
	asked  map[string]bool
	done   map[string]bool
	probes []probe
	hit    map[string]bool
}

func newOracle(m *engine.Model, ids []int32, records, pairs []pair, asked []int, k int) *oracle {
	// token -> char offset map over the concatenated pieces
	var sb strings.Builder
	start := make([]int, len(ids)+1)
	for i, t := range ids {
		start[i] = sb.Len()
		sb.WriteString(m.Vocab.Piece(t, false))
	}
	start[len(ids)] = sb.Len()
	text := sb.String()
	tokAt := func(c int) int { return sort.Search(len(ids), func(i int) bool { return start[i+1] > c }) }
	o := &oracle{nPos: len(ids), k: k, spans: map[string][][2]int{}, asked: map[string]bool{}, done: map[string]bool{}, hit: map[string]bool{}}
	from := 0
	for _, r := range records {
		s := fmt.Sprintf("key %s has value %s", r.key, r.value)
		j := strings.Index(text[from:], s)
		if j < 0 {
			panic("record not found: " + s)
		}
		lo := tokAt(from + j)
		hi := tokAt(from+j+len(s)-1) + 1
		o.spans[r.key] = append(o.spans[r.key], [2]int{lo, hi})
		from += j + len(s)
	}
	for _, i := range asked {
		o.asked[pairs[i].key] = true
	}
	return o
}

func (o *oracle) observe(f any, cur string) {
	ph, ok := f.(perHeader)
	if !ok {
		return
	}
	// current line being generated
	line := cur
	if i := strings.LastIndex(cur, "\n"); i >= 0 {
		line = cur[i+1:]
	}
	line = strings.TrimSpace(line)
	var key, stage string
	if strings.HasSuffix(line, "=") {
		key, stage = strings.TrimSuffix(line, "="), "eq"
	} else if o.asked[line] {
		key, stage = line, "key"
	} else {
		return
	}
	if !o.asked[key] || o.done[key+stage] {
		return
	}
	o.done[key+stage] = true
	tops, err := ph.QueryKCachePerHead(o.nPos, o.k)
	if err != nil {
		panic(err)
	}
	sp := o.spans[key]
	p := probe{key: key, stage: stage, n: len(sp), cov: make([]int, len(tops)), first: make([]bool, len(tops)), last: make([]bool, len(tops))}
	for h, top := range tops {
		for b, s := range sp {
			for _, pos := range top {
				if pos >= s[0] && pos < s[1] {
					p.cov[h]++
					if b == 0 {
						p.first[h] = true
					}
					if b == len(sp)-1 {
						p.last[h] = true
					}
					break
				}
			}
		}
	}
	o.probes = append(o.probes, p)
}

func reportOracle(all []*oracle, k int) {
	if len(all) == 0 {
		return
	}
	for _, stage := range []string{"key", "eq"} {
		var ps []probe
		var hits []bool
		for _, o := range all {
			for _, p := range o.probes {
				if p.stage == stage {
					ps = append(ps, p)
					hits = append(hits, o.hit[p.key])
				}
			}
		}
		if len(ps) == 0 {
			fmt.Printf("oracle[%s]: no probes fired\n", stage)
			continue
		}
		nh := len(ps[0].cov)
		allH := make([]int, nh)
		firstH := make([]int, nh)
		lastH := make([]int, nh)
		anyAll, anyFirst, anyLast := 0, 0, 0
		missAnyAll, miss := 0, 0
		for i, p := range ps {
			a, fi, la := false, false, false
			for h := 0; h < nh; h++ {
				if p.cov[h] == p.n {
					allH[h]++
					a = true
				}
				if p.first[h] {
					firstH[h]++
					fi = true
				}
				if p.last[h] {
					lastH[h]++
					la = true
				}
			}
			if a {
				anyAll++
			}
			if fi {
				anyFirst++
			}
			if la {
				anyLast++
			}
			if !hits[i] {
				miss++
				if a {
					missAnyAll++
				}
			}
		}
		order := make([]int, nh)
		for i := range order {
			order[i] = i
		}
		sort.Slice(order, func(a, b int) bool { return allH[order[a]] > allH[order[b]] })
		n := len(ps)
		fmt.Printf("oracle[%s] K=%d probes=%d bindings/key=%d\n", stage, k, n, ps[0].n)
		fmt.Printf("  any head covers ALL bindings: %d/%d   first: %d/%d   latest: %d/%d\n", anyAll, n, anyFirst, n, anyLast, n)
		fmt.Printf("  on model MISSES, any head covers all: %d/%d\n", missAnyAll, miss)
		fmt.Printf("  top heads by all-covered (blk-order idx: all/first/latest):")
		for _, h := range order[:min(6, nh)] {
			fmt.Printf(" a%d.h%d:%d/%d/%d", h/16, h%16, allH[h], firstH[h], lastH[h])
		}
		fmt.Println()
	}
}
