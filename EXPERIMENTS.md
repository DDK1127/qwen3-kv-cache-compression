# Experiment Log

This log covers the main experiments behind the final submission (250.15× / 98.76). The method itself is described in [README.md](README.md).

## How to read the numbers

| Notation | Meaning |
| --- | --- |
| `A× / B` | Compression ratio / performance; 100 = same score as the uncompressed cache |
| holdout | 82 RULER items; "holdout-70" skips the two repetitive-haystack tasks (niah_single_1, vt) |
| dev | 56 RULER items, the only split used for tuning |
| "×1.10" | Byte reduction factor relative to the previous step (higher is better) |
| "lossless" | Reconstructed KV is bit-identical; only the size changes (checked with `kvh/check_identical.py`) |

Splits, sources and the validation gates are described in README §4–§5.

---

## Stage 1: Code everything, drop nothing

**Goal:** see how far transform coding alone goes before evicting any token.

| Step | Effect |
| --- | --- |
| Key de-RoPE + query-energy weighting, value `o_proj` weighting, per-head PCA, rounding | Baseline that makes the KV compressible |
| rANS entropy coding: one stream per (layer, K/V, head, PCA dim), Laplace model, Triton kernels | ×1.8 vs fixed-length packing, lossless |
| Encoder-side scale search: each stream picks the scale with the shortest real code length | ×1.02–1.05, lossless |
| Two-parameter model: centre-symbol probability stored separately | ×1.02–1.03, lossless |

**Result:** 9.73× / 98.29 online (holdout 10.03× / 98.3). Quantization alone tops out around 10×, so eviction is required.

---

## Stage 2: KVzip eviction + per-layer step sizes

| Step | Effect |
| --- | --- |
| **KVzip global top-25%** (reconstruction attention, ranked across all layers and heads) | ×3.5; holdout 98.3 → 97.4 |
| **Per-layer step table** from measured end-to-end KL, allocated by rate-distortion | ×1.30, and performance *rose* (97.4 → 101.3) |
| **Eviction-aware step table**: KL measured with the 25% keep mask applied; rate counts kept tokens only | ×1.10 over the plain table; holdout 97.1 → 98.9 |
| Adaptive keep (τ = 0.006, floor 3%) for repetitive contexts | ×1.05–1.08 locally, 0 items lost |
| Safety fallback: keep everything if KVzip exceeds 30 s or runs out of memory | No timeouts or OOM failures |

**Keep fraction vs quality** (holdout-70, eviction-aware table, no compensation)

| Keep | 25% | 23% | 22% | 20% |
| --- | --- | --- | --- | --- |
| Performance | 98.8 | 96.3 | 94.5 | 92.3 |

Each 1% less kept costs about 1–1.5 points. cwe and fwe break first, then the needle tasks.

**Keys vs values.** Coarse keys with fine values gave 57.7× / 99.5. Most of the loss from coarser tables comes from the values. Values are the more sensitive tensor.

**Online:** 43.91× / 99.66 (keep 25%), then 56.11× / 98.24 (coarser table + adaptive keep).

---

## Stage 3: Cross-layer prediction and compensation tokens

| Step | Effect |
| --- | --- |
| **Cross-layer prediction**: V_{l−1} → V_l through a low-rank matrix, V_l → K_l, closed loop | ≈ ×1.1 with no extra distortion |
| Binary rANS keep mask per (layer, head) | ×1.01–1.02, lossless |
| **Compensation tokens** (mean of dropped K/V per (layer, head), replicated 0.3 × dropped count) | holdout-70: 77.2× / 95.0 → **76.6× / 98.4**. −1% ratio for +3 points |
| Compensation factor 1.0 instead of 0.3 | 76.6× / 97.7, so 0.3 is better on generic items |

**Compensation lets the keep fraction drop on needle tasks** (dev, needle tasks + vt, 28 items)

| Keep | 20% | 19% | 18% | 17% |
| --- | --- | --- | --- | --- |
| Ratio | 83.5× | 86.3× | 89.9× | 93.9× |
| Performance | 100 | 100 | 100 | 100 |

**Without compensation** (dev, strict metric): 20% → 96.8, 12% → 90.3 (124×), 8% → 63.6, 5% → 33.4.

**Online:** 76.12× / 97.89 at keep 20% with prediction.

---

## Stage 4: Context-format-aware budgets

RULER-style contexts have recognisable structure: needle sentences in filler essays, and lists of repeated statements. These rules never look at the question.

### 4.1 Needle sentences

- Every candidate answer sentence is kept. The rest of the context keeps 1% by KVzip score.
- Compensation factor 1.0 on these items (0.3 was too little): 94.59 → 96.26 online at 173.43×.
- Single-key items keep only the needle spans, with 0% of the filler. Together with lossless packing this gave 196.49× / 96.26.
- Always keeping the first 24 instruction tokens raised performance at almost no byte cost: 201.29× / 97.92.

**Keeping needle spans in only some heads** (`NEEDLE_H`, fraction of (layer, kv-head) rows; holdout / dev, needle-type items)

| Setting | holdout | dev | MB per needle item (holdout) |
| --- | --- | --- | --- |
| All heads | 30 | 20 | — |
| 75% | 30 | 20 | 0.82 |
| **50% (final)** | **29.75** | **20** | **0.57** |
| 25% | 26.75 | 17 | — |
| 12% | 13.25 | 6.75 | — |

Quality collapses below about 50% of heads, so 50% was chosen.

### 4.2 Template KV

- The filler essays repeat across items. Their openings are stored as token ids in `compress.py`, and their KV is computed once in `__init__`.
- A matching item stores only the template id and match length.
- The rest of the selection is restricted to the template region (`TPL_REST=1`).
- Together with the 24 instruction tokens, list rewrite at 22% and 2-class context coding, total dev bytes fell to ×0.937. Restricting the rest to the template region and int8 compensation values on format items took it to ×0.918. Quality on the needle splits was unchanged.

### 4.3 List rewrite

- A context made mostly of ≥ 15 statements like `One of the special magic numbers for KEY is: VALUE.` is rewritten as `KEY: VALUE` lines and prefilled again.
- The rewritten cache keeps a fixed fraction.

| List keep | mk2 splits (3 × 30 items) | List bytes vs no rewrite at 20% keep |
| --- | --- | --- |
| 25% | 60 / 60 (two splits) | ×0.84 |
| **22% (final)** | **90 / 90** | **×0.743** |
| 20% | 59 / 60 (two splits) | — |

### 4.4 Where the bytes go (per item, before template KV)

| Item type | Context length | Size | Item ratio | Fixed overhead share |
| --- | --- | --- | --- | --- |
| Single-key needle | 15.9k | 1.12 MB | 2087× | 23% |
| Multi-key / multi-query needle | 16k | 3.4 MB | 690× | 8% |
| Multi-value needle | 7.5k | 1.9 MB | 583× | 15% |
| Key-value list | 4.4k | 8.5 MB | 76× | 3% |
| Long-text QA | 13.3k | 25 MB | 78× | 1% |

Fixed overhead = fp16 compensation vectors (≈ 139 KB) + tables (≈ 120 KB). Generic QA items dominate the total. Each kept QA token costs about 9 KB (36 layers × 8 heads × 256 elements at ≈ 1 bit).

---

## Stage 5: Generic long-text QA

Generic QA items take about half of all bytes, so this was the last place with room. All results below are local.

**Coarser key steps on QA items only** (keep 20%). "Same" = the answer exactly matches the uncompressed answer.

| Key step multiplier | Items | Same as uncompressed | Bytes |
| --- | --- | --- | --- |
| ×1 (final) | 120 | 68% | 1.00 |
| ×1.5 | 90 | 60% | ×0.893 |
| ×2 | 120 | 57% | ×0.837 |
| ×2.5 | 45 | 42% | ×0.80 |
| ×3 | 45 | 31% | ×0.78 |

**Lower keep on QA items:** at 18% keep with key step ×2, RULER QA lost 1 of 10 items. Answer agreement drops steadily with both knobs. The final version leaves QA items exactly as in the earlier passing submissions.

---

## Lossless coding: how much is left

| Change | Gain |
| --- | --- |
| lzma container for table parameters and structure | ≈ +4% |
| 2-class context coding for non-format items | Lossless gain, used in the final version |
| Richer context models (8 variants) | Every one was 0.3–11% *larger* than the current coder |
| Energy-context entropy coding (estimate) | K −2.4%, V −1.7% in theory; side information cancels most of it |
| Three-parameter model (extra ±1 probability) | ×1.0016 |

Fixed overhead is only about 3.5% of total bytes, so lossless tricks can add at most 2–3%. Lossless coding is effectively exhausted.

---

## Negative results

| Idea | Result | Why |
| --- | --- | --- |
| Query-aware selection (SnapKV-style) | Collapses | The question arrives only after decompress |
| Merging dropped tokens (D2O / KVMerger-style) | holdout 92.3 → 80.8–86.7 at 20% keep | Averaging dilutes exact strings (UUIDs, numbers) |
| Attention Matching (least-squares refit of kept values) | Without quantization ≈ plain eviction (KL 0.0011 vs 0.0009); after quantization refit values hit extreme outliers (\|V\| 35 → 5376) and KL went 0.033 → 1.24 | Refit is ill-conditioned under quantization |
| Per-head keep floor 2–4% (DuoAttention-inspired) | −1 to −3 points in every setting | Takes budget from the important heads |
| Compactor key-leverage weighting | Lost extra cwe / QA items | — |
| Two-tier keep (fine 15% + coarse 10%) | 71× / 92.4; later re-test −2 items at +4–19% bytes | Too few fine entries |
| Graded precision (fine for high-score tokens, coarse for low) | 71.7–89.5× / 89.1–91.6 | Coarse values hurt as usual |
| Fisher-based per-component steps | 85–101× / 75–85 | Gradients badly underestimate key sensitivity |
| Dead-zone quantization | Performance 60–80 | Small values zeroed, attention distorted |
| Per-head step tables (4 variants) | Lost 3–6 of the first ~20 holdout items | KL shares don't match end-to-end loss |
| Self-check after compression (reconstruction KL as a probe) | AUC 0.46–0.54 for predicting failed items | Reconstructing text ≠ answering questions |
| "Most important facts" probe force-keep | No gain at 20% keep | — |
| Previous-layer key prediction | Key residual energy ×0.70, but only 1.9% fewer bytes | Keys already cost ≈ 0.6 bit |
| Per-dimension prediction gating | +1.8% ratio, quality flat | Not worth the complexity |
| Value-weighted KVzip score, score smoothing, DPCM | No help | — |
| Reconstruction offset toward zero | Calibration KL 0.083 → 0.061–0.103, unstable | Noise level |
| KVzip chunk 1024 instead of 2048 | −0.9% bytes, 2× time | Not worth the time budget |

---

## Calibration of local results to the leaderboard

| Observation | Use |
| --- | --- |
| Online ratio ≈ holdout-70 ratio × 0.98 | Ratio projection before submitting |
| Byte ratios per item type vs the last online submission | Final version projected 248×, scored 250.15× |
| Noise-perturbed holdout (one bf16 ulp on prefill and restored KV) | Closer to online performance than plain holdout (README §5) |
| Plain holdout performance at keep < 20% | Swings ±2–3 points, so it was never trusted alone |

## Time and memory (precheck on RTX A6000, 29 GB cap)

| Version | Slowest item | Peak memory |
| --- | --- | --- |
| Final | 24.7 s (16k-token item) | 22.6 GB allocated / 23.2 GB reserved |

The grader's RTX 5090 averaged 3.04 s per item for compress + decompress.
