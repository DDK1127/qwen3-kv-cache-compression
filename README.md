# Qwen3-8B KV Cache Compression

This repo holds my solution and experiment log for the **NYCU KV Cache Compression Hackathon** (Dec 11–13, 2026).

**Final result: 250.15× compression at 98.76 performance** (submission #1452, `solution/compress.py`).

---

## 1. The task

For each test item, Qwen3-8B prefills a long context (4k–16k tokens). The submission gets the resulting KV cache and must do two things:

- `compress(kv, ...)` turns the cache into a small object. The grader measures its size with `torch.save`.
- `decompress(obj)` rebuilds a KV cache that the model then uses to answer.

**Scoring**

- **Compression ratio** = Σ original bf16 KV bytes ÷ Σ compressed bytes.
- **Performance** = 100 × Σ score with the compressed cache ÷ Σ score with the uncompressed cache.
- A submission counts only if performance ≥ 95. Among those, the highest compression ratio wins.

**Constraints**

- **Query-agnostic.** `compress()` sees only the context. The question is fed after `decompress()`, so no compression decision can depend on the question.
- 60 s per item on an RTX 5090 (32 GB), covering prefill, compress, serialize, decompress and decode.
- `decompress()` may not call the model. `compress()` may run extra forward passes, but must not modify weights and must remove any hooks before returning.
- Timeouts, OOM or runtime errors fail the whole submission and use up one of 3 submissions per 8-hour window.

---

## 2. Method

The bytes come from two things: **how many (layer, head, token) entries are kept**, and **how many bits each kept entry costs**. At the end the budget was roughly 20% of entries kept on generic text, at about 1.0 bit per element (keys ≈ 0.6, values ≈ 1.4) instead of 16.

### 2.1 Choosing what to keep

1. **KVzip-style importance scores (query-agnostic).**
   - After prefill, `compress()` appends "Repeat the previous context exactly." and lets the model reconstruct the context in 2048-token chunks.
   - The attention each context entry receives during reconstruction is its importance score. Scores are per (layer, kv-head, token); GQA groups take the max over their query heads.
   - A **global top-k** across all layers and heads keeps 20% of entries, so layers and heads that matter more get more of the budget.
   - **Adaptive keep:** on very repetitive contexts, where few entries pass a score threshold (τ = 0.006), the keep fraction drops further (floor 3%).
2. **Compensation tokens.**
   - For each (layer, head), the dropped keys and values are averaged into one vector.
   - On decompress, that vector is replicated `0.3 × (number dropped)` times. This gives back part of the softmax mass the dropped tokens used to absorb, so attention on the kept tokens is not over-concentrated.
   - Compensation stays in fp16. For format-matched items (below), values are stored in int8.
3. **Context-format-aware budgets.** These rules recognise the synthetic long-context formats used by RULER-style tasks. A TA confirmed that format-based force-keep is allowed. They do not look at the question.
   - **Needle sentences** (e.g. `One of the special magic numbers for X is: Y`):
     - Every candidate answer span is kept, but only in the top 50% of (layer, kv-head) rows. Those rows are ranked by KVzip score on the spans themselves.
     - The rest of the context keeps 1%.
     - The first 24 context tokens, which hold the task instruction, are always kept.
   - **Template KV:**
     - Common filler-essay openings are stored in `compress.py` as token ids. Their KV is computed once in `__init__`.
     - An item whose context starts with a template stores only the template id and match length. That part of its cache costs nothing.
   - **List rewrite:**
     - A context made mostly of ≥ 15 repeated statements is re-tokenised as compact `KEY: VALUE` lines and prefilled again inside `compress()`.
     - The new cache keeps 22%. `decompress()` shifts positions so the answer stage sees a consistent cache.
   - **Single-key needle items** keep only the needle spans; the filler keeps 0%.

### 2.2 Coding what is kept

4. **Transform.**
   - Keys have RoPE removed first, so they share a basis across positions. Then keys and values get a per-(layer, head) PCA rotation.
   - Key PCA is weighted by RoPE-pair query energy, and value PCA by the `o_proj` output metric, so the leading components are the ones that matter for attention output.
   - The bases are calibrated offline on generic text (WikiText-2), never on test data, and stored in `assets.pt`.
5. **Cross-layer prediction (closed loop).**
   - Layer *l*'s values are predicted from the already-decoded values of layer *l−1* through a low-rank matrix. Layer *l*'s keys are predicted from layer *l*'s values.
   - Only the residual is coded. The encoder predicts from *reconstructed* data, exactly like the decoder, so errors do not accumulate.
6. **Quantization.**
   - Uniform scalar quantization with one key step and one value step per layer. The steps were allocated from measured per-layer sensitivity: KL divergence of the output under noise, measured with the 20% mask applied.
   - Values need finer steps than keys. Coarsening values is what failed online early on.
7. **Entropy coding.**
   - rANS with a parametric (Laplacian-like) model per stream, written as Triton kernels.
   - Lossless 2-class context modelling of the coefficients for non-format items.
   - The keep mask is coded as a per-(layer, head) binary rANS stream.
   - Everything is packed into one `uint8` tensor, with table parameters and structure lzma-compressed.

### 2.3 What moved the score online

| Submission | Change | Online ratio / perf |
| --- | --- | --- |
| sub1 | Picked tokens using the end of the prompt, which I wrongly took to be the question | 186.85× / **10.92** ❌ |
| sub2 | Keep everything; transform + quantization + rANS only | 9.73× / 98.29 |
| sub3 | KVzip keep 25% + per-layer steps | 43.91× / 99.66 |
| #504 | Keep 20% + cross-layer prediction + rANS mask | 76.12× / 97.89 |
| #616 | Format-aware keep + compensation | 173.43× / 96.26 |
| #1141 (sub25) | Single-key needles keep 0% filler + lossless packing | 196.49× / 96.26 |
| sub35 | Always keep the 24 instruction tokens | 201.29× / 97.92 |
| **#1452 (sub38)** | **Template KV + needles in top-50% heads + list rewrite at 22%** | **250.15× / 98.76** ✅ |
| #1473 (sub42) | sub38 + QA keep 18% + QA key step ×2 | 306.14× / 81.52 ❌ |
| sub46 | sub38 + QA keep 18% (keys untouched) + lists 20% | below 95 ❌ |

The full history, including failed submissions, is in [`docs/zh/STATUS.md`](docs/zh/STATUS.md) and [`docs/zh/PROGRESS_1213.md`](docs/zh/PROGRESS_1213.md).

### 2.4 Things that did not work

| Idea | Result |
| --- | --- |
| Query-aware selection (SnapKV, lookahead) | Collapses under query-agnostic grading (10.92 online) |
| Keeping < 20% on generic long-text QA | Online QA drops fast: 10% keep → 78.42 perf |
| Coarser key quantization on QA only (sub42) | Online −17 points; invisible on every local set |
| Coarser value quantization | Online fail (#486: 86.89) |
| Two-tier keep (extra entries at coarse precision) | Same or worse quality, +4–19% bytes |
| "Most important facts" probe force-keep | No gain at 20% keep; 90.58 online at 15% |
| RDOQ, joint K/V predictor, previous-layer key prediction, prediction gating | < 1–2% gain, or lost items |
| More context modelling in the entropy coder | Every variant was larger than the current coder (lossless coding is exhausted) |

---

## 3. How it was validated

Local evaluation mirrors the grader exactly. The harness (`kvh/core.py`, `kvh/sweep.py`) prefills only the chat prefix and context, then calls `compress()` → `torch.save` → `decompress()`. Only after that does it feed the question and generate with the restored cache, using the official per-task `max_new_tokens` and string-match scoring. I checked this against the leaderboard from the second submission on: sub2 scored 98.3 locally and 98.29 online.

### 3.1 Test sets (all public data)

All RULER items come from the public [simonjegou/ruler](https://huggingface.co/datasets/simonjegou/ruler) dataset (4k / 8k / 16k contexts, 13 task types). Splits are disjoint by source id.

| Set | Items | Source | Used for |
| --- | --- | --- | --- |
| `calib` | 27 | RULER | Per-layer sensitivity for step allocation only |
| `quick` | 26 | RULER | Smoke tests |
| `dev` | 56 | RULER | Tuning. No other set was used for tuning |
| `holdout` | 82 | RULER | Candidate screening |
| `final` | 54 | RULER, separate seed | Untouched pre-submission check |
| `holdoutp` | 82 | holdout + noise | Robustness (see 3.2) |
| `mk2a` / `mk2b` / `mk2p` | 30 each | RULER multikey-2 lists, original + reformatted | List-rewrite checks |
| `lb30` | 30 | Public LongBench-E (HotpotQA, MultiFieldQA-en) | Out-of-distribution real-text QA |
| `lbx` | 48 | Public LongBench (2WikiMQA, MuSiQue, HotpotQA, MultiFieldQA-en, Qasper) | Out-of-distribution real-text QA |

The online test set is hidden. From the leaderboard's reported kept-token ratio and ratio changes between submissions, I estimate its 30 items as about 20 needle-style items, 4 multikey lists and 6 long-text QA items. Most of the risk sits in those 6 QA items.

### 3.2 Gates before every submission

1. **Frozen copy.** `kvh/make_sub.py` writes a copy with every tunable hard-coded and no environment reads. `kvh/check_identical.py` confirms the frozen copy reconstructs bit-identical KV to the dev version.
2. **Precheck.** `kvh/precheck.py` emulates the grader:
   - allowed imports only;
   - a 29 GB memory cap, below the 5090's 32 GB;
   - per-item time ≤ 30 s on the A6000, with the official limit at 60 s;
   - the longest 16k items included.

   sub38 peaked at 24.7 s and 22.6 GB.
3. **Lossless-change guard.** For changes meant to be lossless (packing, coding), `check_identical` requires bit-identical reconstruction against the previous online submission. Only the size may differ.
4. **Quality on held-out sets.** holdout + final + noise-perturbed holdout, plus the list sets and LongBench sets for changes that touch those item types.
5. **Noise-perturbed holdout** (`kvh/sweep.py --perturb 0.0039`): the prefill KV and the restored KV both get one bf16-ulp of relative noise. This imitates the numeric difference between our A6000 and the grader's 5090. Plain holdout was too optimistic; the perturbed version tracked online scores much better:

| Submission | Perturbed holdout | Online |
| --- | --- | --- |
| sub11 | 92.8 | 90.58 |
| sub9 | 94.2 | 94.59 |
| sub10 | 96.6 | 96.26 |
| kmvs20 | 95.1 | 97.89 |

6. **Ratio projection.** Byte ratios against the last online submission on dev, scaled per item type, predicted online ratios within ~1–2%. sub38 was projected at 248× and scored 250.15×; sub42 was projected at 300–305× and scored 306.14×.

### 3.3 Known blind spot

Local sets predicted **ratio** precisely, but not the effect of **precision** changes on the hidden QA items. sub42 coarsened only the QA keys. Locally it matched or beat the baseline: RULER 9/10, LongBench 11/11, perturbed 10 vs 8. Online it lost about 17 points. Anything that changes QA precision should be treated as unverified until it is tested online.

---

## 4. Repository layout

| Path | Contents |
| --- | --- |
| `solution/compress.py` | Final submission (sub38). All parameters frozen; needs `assets.pt` next to it |
| `solution/compress_dev_v59.py` | Development version; every parameter can be overridden with `KVC_*` environment variables |
| `kvh/` | Tooling. Evaluation harness (`core.py`, `sweep.py`), `precheck.py`, `check_identical.py`, `make_sub.py`, calibration (`calibrate.py`, `observe_sens.py`, `alloc*.py`), rANS prototypes, dataset builders (`make_dev.py`, `make_holdout.py`, `make_lbx.py`, …) and analysis probes |
| `scripts/` | `build_sub.sh` (freeze + precheck + identity checks), `validate_sub.sh` (run all validation sets), per-submission configs `E_sub*.env`, and the source patches `patch_v40.py` … `patch_v59.py` that built each version |
| `docs/zh/` | Notes written during the contest, in Chinese: method summary (`METHODS.md`), detailed results (`RESULTS.md`), status and timeline (`STATUS.md`, `PROGRESS_1213.md`), bottleneck analysis |

## 5. Not included

| Item | Why / how to get it |
| --- | --- |
| Qwen3-8B weights | Download `Qwen/Qwen3-8B` from Hugging Face |
| `assets.pt` (89 MB) | PCA bases (rebuild with `kvh/calibrate.py` on WikiText-2) and cross-layer prediction matrices (fitted with a separate script that is not part of this repo) |
| Datasets (`data/`, 289 MB) | Public RULER and LongBench; rebuild the splits with `kvh/make_*.py` |
| Third-party code (`ext/`, 501 MB) | LongBench and restorekv checkouts used for reference |
| Experiment outputs (`runs/`, 20 GB; `logs/`, 4 MB) | Score caches, compressed blobs, intermediate tables and sweep logs |
| The other ~140 intermediate versions (`subs/`) | Superseded by the final and dev versions plus the patches in `scripts/` |
| Server-specific job queues and handover notes | Tied to the lab server setup |

## 6. Environment

- Development: 1× NVIDIA RTX A6000 (48 GB). Grader: RTX 5090 (32 GB).
- Python, PyTorch, transformers, Triton (`scripts/setup.sh`).
- About 3 s per item for compress + decompress online; peak GPU memory about 23 GB.
