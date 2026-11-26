# qwenputer-recall: Order-Addressable Attention Implant

## Starting point: the information is not lost

Qwen3.5-9B's 8 GQA layers keep an exact, uncompressed KV cache of every token. The DeltaNet layers blend overwritten values, but the attention layers still hold every `(key, value_i)` binding at a distinct position. The failure is in **selection**: when a query matches 3 keys, softmax spreads mass across them, and the blurry DeltaNet residual tips the result. Overwritten-key accuracy is 62.5% (partly works) and history is 6.2% (the model has no "earliest" prior). That pattern points to a missing **temporal addressing primitive**, not missing storage.

So the highest-leverage implant does not add memory. It adds one exact operation to existing attention: **"among the matching keys, pick by order (latest, first, or k-th)."**

**Verify this before building.** Run an oracle test. On failing MQAR cases, check whether a GQA head's top-scoring positions include all 3 bindings for the queried key. If they do, this design is right. If the bindings are already smeared before the GQA layers, use the fallback writer described in the last section.

---

## 1. Read / Compute / Write

### Read: the trigger probe
- A linear probe `p = σ(w·h_ℓ + b)` on the residual stream at one mid-depth layer, before the first targeted GQA layer.
- It detects the condition "the current query matches multiple prior bindings and needs an order choice."
- A second 3-way linear head chooses the mode: `{latest, first, off}`. It can be extended to k-th.
- An optional cheaper, exact signal: a "multi-match" detector computed from the attention scores themselves. Fire when the count of keys within margin δ of the max score is ≥ 2. This needs no learned weights, so it cannot misfire on single-match cases.

### Compute: exact order bias in weight space
In selected GQA heads (the retrieval heads found in the oracle test), augment each key with 2 extra dimensions encoding normalized position. Augment the query with a gated coefficient:

```
k̃_j = [k_j ; t_j ; 1]              t_j = j / T   (monotone position code)
q̃   = [q   ; g·β·s ; -g·β·s·t_q]   s = +1 (latest) / -1 (first)
score_j = q·k_j + g·β·s·(t_j - t_q)
```

- This is a linear read-write end: a rank-2 ALiBi-style bias whose sign and strength are switched by the probe.
- With β large and the candidate set pre-filtered, it becomes an exact argmax-by-order among the matching keys.
- To keep content matching dominant, apply the bias only to keys within margin δ of the top content score. This is a ReLU gate: `bias_j = ReLU(score_j − (max − δ)) > 0 ? order_bias : -∞`.
- The result is a ReLU circuit computing "max over position, restricted to the matching set." It is a WSM-style exact operation, not a learned soft preference.

### Write: latent, into the attention computation
- No token forcing and no extra tokens.
- The write target is the **attention logits / KV augmentation** of the GQA layers, which falls under the "latent write into cached state" category.
- The retrieved value then flows through the frozen downstream layers normally, so the model verbalizes it in its own way. This is what keeps the implant task-general.

### Optional second write: DeltaNet de-confusion
When the implant fires, apply a WSM forget-mask-style latent write. Damp the DeltaNet layers' output contribution (scale `o_t` by `1−g·α`) on the answer token for the matched key subspace, so the stale blend does not fight the clean attention readout. Ablate this; it may be unnecessary.

---

## 2. Dormancy (bit-for-bit)

- The gate is hard: `g ∈ {0,1}` after thresholding with hysteresis.
- When `g=0`, the Go engine **skips the augmented path entirely** and runs the stock Vulkan attention kernel. This is a branch, not a multiply-by-zero, so output is bitwise identical, including float rounding.
- The augmented kernel is a separate shader variant: stock FlashAttention plus 2 dims plus the margin mask. It is dispatched only on fired tokens, typically just the answer position.
- Cost when dormant is one dot product per token for the probe, or zero if you use the score-margin detector. That detector is computed inside the attention kernel, so it needs a small kernel change but no extra pass.
- The position code `t_j` is computed from indices on the fly, so nothing new is stored in the KV cache.

---

## 3. Why no context bloat and no Bitter Lesson trap

**No context bloat**
- Memory is the existing KV cache, so there are zero extra tokens, retrieved text, or scratchpad.
- Overhead is O(1) params per head plus a mask over the already-computed score row.

**No Bitter Lesson trap**
- The implant supplies a **primitive** (order-selective lookup), not task logic. It does not parse "key=value", hash strings, or know what MQAR is.
- *What* counts as a key and a match is still learned (frozen QK). *When* to use order, and which order, is learned (the probe), and can be trained further.
- It scales with context automatically, because it rides on full attention.
- Training is minimal and general:
  1. Fit the probe and mode head on a mix of synthetic and natural "most recent / original value" data: code variable reassignment, edited documents, dialogue corrections.
  2. Optionally RL with the implant available, rewarding correct answers. This teaches the model to put its query into a state that triggers the implant, so the model learns to rely on it.
- Exactness lives only in the narrow sub-operation where gradient descent demonstrably fails at 9B scale, which is ordinal selection among duplicates. That is the WSM sweet spot.

---

## Fallback writer (if the oracle test fails)

If the GQA layers do not cleanly separate the bindings:

1. Add a **binding writer probe** that, on binding events, appends one pseudo-KV entry per event to a side cache attended only by implant heads. Each entry holds a `(k_sketch, v_hidden, t)` triple.
2. The read side is the same order-biased attention over that side cache.
3. It is still latent with no tokens, but it adds roughly 1 entry per binding of memory.

Only take this path if the evidence requires it. The main design touches zero storage.

---

## Expected impact

| Task | Projected | Why |
|---|---|---|
| Overwritten-key MQAR | ~100% | "latest" is an exact argmax among matches |
| History (first value) | ~100% | "first" is the same op with the sign flipped |
| Single-hop | 100% | Unchanged: the implant is dormant, or a no-op when there is only one match |
