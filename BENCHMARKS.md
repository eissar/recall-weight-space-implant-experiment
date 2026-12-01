# Associative Recall Benchmarks (10-Minute Budget)

Target model: `models/Qwen3.5-9B-Q4_0.gguf` via [eissar/golem](https://github.com/eissar/golem) on Vulkan (~2,250 tok/s prompt eval, ~108 tok/s generation on the original machine).
The Go module pins the published Golem fork in `go.mod`; the GGUF model is not included. Run `go build -o recall-benchmark .` and pass `-model` if the model is elsewhere. Vulkan requires a compatible device and driver; use `-vulkan=false` for CPU.

Only the MQAR benchmark and diagnostic oracle are implemented here; the implant, RULER and BABILong are planned, not implemented. The timings below are estimates, not portable guarantees.

## 1. MQAR (Multi-Query Associative Recall) — **Start Here**
- **Source:** Hazy Research / Zoology
- **Why:** Specifically designed to test associative recall limits in linear-attention / SSM models (relevant for Qwen3.5's 3:1 Gated Delta Net to Full Attention architecture).
- **Format:** Key-value pairs embedded in a sequence, followed by multiple lookup queries at the end.
- **Sweep:** Vary number of KV pairs (e.g., 16, 32, 64, 128, 256) and context length / distractor padding (512, 1k, 2k, 4k, 8k).
- **Scoring:** Exact match per queried key.
- **Estimated time:** ~1–2 minutes for 200+ samples.

## 2. RULER (NVIDIA) — Planned
- **Source:** NVIDIA RULER long-context benchmark
- **Tasks to include:**
  - **S-NIAH / MK-NIAH:** Single / Multi-Key Needle-in-a-Haystack
  - **MQ-NIAH / MV-NIAH:** Multi-Query / Multi-Value retrieval
  - **VT (Variable Tracking):** Multi-hop assignment chains (`X = val; Y = X; ...`)
- **Sweep:** 25 samples × 4 tasks × 3 context lengths (1k, 4k, 8k) = 300 runs.
- **Scoring:** Exact match / substring match.
- **Estimated time:** ~6–8 minutes.

## 3. BABILong (`qa1`–`qa3`) — Planned
- **Source:** `RMT-team/babilong`
- **Why:** Tests fact retrieval + multi-hop reasoning embedded in natural-text distractors (PG19) rather than synthetic noise.
- **Sweep:** 20 samples × 3 tasks × 3 context lengths (1k, 4k, 8k) = 180 runs.
- **Scoring:** Exact match.
- **Estimated time:** ~3–4 minutes.

## Historical read-path idea
An earlier token-injection approach proposed triggering `QueryKCache` on `<query>...</query>` delimiters and inserting retrieved spans into generation. It is not implemented in the current benchmark and is distinct from the latent attention implant in `PROPOSAL.md`.

## Dev loop (baseline and oracle)
`./recall-benchmark -ctxs 1024 -kvs 32,64 -updates 2 -samples 4 -queries 8 [-history]` (~32s on the original machine, no `-oracle`; omit brackets when using `-history`).
Recorded baseline: latest 41/64 (64.1%), history 16/64 (25.0%). Borderline result → raise `-samples`, not `-queries`. Confirm at 4096 at the end.
Diagnostic oracle (d3d127d): all 3 bindings in some head's top-6 in 64/64 probes. Candidate heads: a1.h5, a0.h13 (first-leaning); a2.h10, a5.h4 (latest-leaning); a3.h13 at `=`. This is a coverage probe, not an implant.
