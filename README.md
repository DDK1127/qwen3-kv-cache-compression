# Qwen3-8B KV Cache Compression

This repo holds my solution and experiment log for the **NYCU KV Cache Compression Hackathon** (Dec 11–13, 2026). The full experiment log is in [EXPERIMENTS.md](EXPERIMENTS.md).

## Final result

| Submission | Compression ratio | Performance | Pass (≥ 95) |
| --- | --- | --- | --- |
| **#1452** (`solution/compress.py`) | **250.15×** | **98.76** | ✅ |

- Average kept-token ratio reported by the grader: 79.49%. This includes the template and needle-span positions that are rebuilt rather than stored.
- Average compress + decompress time: 3.04 s per item on the grader's RTX 5090.

---

## 1. The task

For each test item, [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) [[Qwen3]](#references) prefills a long context of 4k–16k tokens. The submission receives the resulting KV cache and implements two functions:

- `compress(kv, ...)` turns the cache into a small object. The grader measures its size with `torch.save`.
- `decompress(obj)` rebuilds a KV cache. The model then answers the question using that cache.

**Scoring**

- **Compression ratio** = Σ original bf16 KV bytes ÷ Σ compressed bytes.
- **Performance** = 100 × Σ score with the compressed cache ÷ Σ score with the uncompressed cache.
- A submission only counts if performance ≥ 95. Among those, the highest compression ratio wins.

**Constraints**

- **Query-agnostic.** `compress()` sees only the context. The question is fed after `decompress()`, so no compression decision can depend on the question.
- 60 s per item on an RTX 5090 (32 GB). The budget covers prefill, compress, serialize, decompress and decode.
- `decompress()` may not call the model. `compress()` may run extra forward passes, but must not modify weights and must remove any hooks before returning.

---

## 2. Method

The byte count depends on two things:
- **how many (layer, kv-head, token) entries are kept**;
- **how many bits each kept entry costs**.

The final version keeps about 20% of entries on generic text. Each kept element costs about 1.0 bit on average (keys ≈ 0.6, values ≈ 1.4) instead of 16.

```
context KV ──► 1. score entries (KVzip reconstruction attention)
           ──► 2. choose what to keep (global top-k + format-aware rules + compensation tokens)
           ──► 3. transform (de-RoPE keys, weighted per-head PCA)
           ──► 4. cross-layer prediction (closed loop, code only the residual)
           ──► 5. per-layer scalar quantization
           ──► 6. rANS entropy coding + lzma container  ──► bytes
```

### 2.1 Scoring entries: KVzip reconstruction attention

The method follows **KVzip** [[KVzip]](#references). After prefill, `compress()` appends the prompt *"Repeat the previous context exactly."*. It then teacher-forces the model to reproduce the context, in chunks of 2048 tokens.

- **Score:** each context entry's importance is the maximum attention it receives during this reconstruction pass. The max is taken over the 4 query heads of each GQA group and over the reconstruction positions.
- **Why it fits this task:** the score does not depend on any question. Query-aware selection such as SnapKV [[SnapKV]](#references) or H2O [[H2O]](#references) does not work here, because the grader only provides the question after `decompress()`.
- **Global top-k:** one ranking covers all layers and heads instead of a fixed per-head budget, so layers and heads that matter more get more of the budget. This is the same direction as Ada-KV [[Ada-KV]](#references).
- **Adaptive keep:** on very repetitive contexts, few entries pass a score threshold. The keep fraction then drops below 20%, with a floor of 3%. Compactor [[Compactor]](#references) motivates this kind of context-dependent budget.
- **Attention sinks:** the first 4 positions are always kept, as in StreamingLLM [[StreamingLLM]](#references).

### 2.2 Choosing what to keep

1. **Global keep 20%** of (layer, kv-head, token) entries by KVzip score.
2. **Compensation tokens.**
   - For each (layer, head), the dropped keys and values are averaged into one vector.
   - On decompress, that vector is replicated `0.3 × (number dropped)` times.
   - This restores part of the softmax mass that the dropped tokens used to take, so attention on the kept tokens is not over-concentrated. The idea is related to the attention-mass preservation in Attention Matching [[AM]](#references).
   - The compensation vectors are stored in fp16. For format-matched items (point 3), the values are stored in int8.
3. **Context-format-aware budgets.**
   - These rules recognise the synthetic long-context formats used by RULER [[RULER]](#references): needle sentences, filler essays and key-value lists.
   - A TA confirmed that format-based force-keep is allowed. None of these rules look at the question.
   - **Needle sentences** (e.g. `One of the special magic numbers for X is: Y`):
     - Every candidate answer span is kept, but only in the top 50% of (layer, kv-head) rows. Those rows are ranked by KVzip score on the spans themselves.
     - The rest of the context keeps 1%.
     - The first 24 context tokens, which hold the task instruction, are always kept.
   - **Template KV:**
     - Common filler-essay openings are stored in `compress.py` as token ids. Their KV is computed once in `__init__`.
     - An item whose context starts with a template stores only the template id and match length.
   - **List rewrite:**
     - Applies when ≥ 15 repeated statements make up most of the context.
     - The statements are re-tokenised as compact `KEY: VALUE` lines and prefilled again inside `compress()`.
     - The new cache keeps 22%. `decompress()` shifts positions so that the answer stage sees a consistent cache.

### 2.3 Coding what is kept

4. **Transform.**
   - Keys have RoPE removed, so one basis works across positions.
   - Keys and values then get a per-(layer, kv-head) PCA rotation, similar in spirit to low-rank KV projection [[Palu]](#references).
   - Key PCA is weighted by RoPE-pair query energy, and value PCA by the `o_proj` output metric. The leading components are therefore the ones that matter most for the attention output.
   - The bases are calibrated offline on generic text (WikiText-2), never on test data.
5. **Cross-layer prediction (closed loop).**
   - Adjacent layers' KV are strongly correlated [[MiniCache]](#references).
   - Layer *l*'s values are predicted from layer *l−1*'s reconstructed values through a low-rank matrix. Layer *l*'s keys are predicted from layer *l*'s values.
   - Only the residual is coded. The encoder predicts from reconstructed data, exactly like the decoder, so errors do not accumulate.
6. **Quantization.**
   - Uniform scalar quantization in the PCA domain, with one key step and one value step per layer (table in §3).
   - The steps were allocated from measured per-layer sensitivity: the KL divergence of the model output under quantization noise, measured with the 20% keep mask applied.
   - This is far below the 2-bit regime of KIVI [[KIVI]](#references). It works because the PCA, prediction and entropy coding remove most of the redundancy first.
7. **Entropy coding.**
   - rANS [[ANS]](#references) with a parametric discretised-Laplace model per stream, implemented as Triton kernels.
   - A lossless 2-class context model for coefficients of non-format items.
   - The keep mask is coded as a per-(layer, head) binary rANS stream.
   - Everything is packed into one `uint8` tensor; table parameters and structure are lzma-compressed.

### 2.4 Progress across passing submissions

| Submission | What was added | Online ratio / perf |
| --- | --- | --- |
| sub2 | Keep everything; transform + quantization + rANS only | 9.73× / 98.29 |
| sub3 | KVzip keep 25% + per-layer steps | 43.91× / 99.66 |
| #504 | Keep 20% + cross-layer prediction + rANS keep mask | 76.12× / 97.89 |
| #616 | Format-aware keep + compensation tokens | 173.43× / 96.26 |
| #1141 | Needle-only keep for single-key items + lossless packing | 196.49× / 96.26 |
| sub35 | Always keep the 24 instruction tokens | 201.29× / 97.92 |
| **#1452** | **Template KV + needle spans in top-50% heads + list rewrite at 22%** | **250.15× / 98.76** |

### 2.5 Ideas tried that did not make the final version

| Idea | Reference | Outcome |
| --- | --- | --- |
| Attention Matching (refit kept values, weighted mass) | [[AM]](#references) | After quantization the refit values got extreme outliers, and KL rose sharply |
| Merging dropped tokens into kept ones | [[D2O]](#references), [[KVMerger]](#references) | Holdout fell from 92.3 to 80.8–86.7 at 20% keep: averaging dilutes exact strings such as UUIDs and numbers |
| Key-leverage-weighted scores | [[Compactor]](#references) | Hurt accuracy |
| Per-head keep floor | [[Ada-KV]](#references) | Hurt accuracy |
| Two-tier keep (extra entries at coarse precision) | — | Same or worse quality, +4–19% bytes |
| Previous-layer key prediction, joint K/V predictor, prediction gating | — | < 2% bytes saved |
| RDOQ (rate-distortion optimised rounding) | — | Worse than simply tuning the step sizes |
| Richer context models in the entropy coder | — | Every variant was larger than the current coder |
| Restore tokens + LoRA to repair an evicted cache | [[RestoreKV]](#references) | Read the code only; not implemented |

---

## 3. Final configuration

All values are hard-coded in `solution/compress.py`. The development version, `solution/compress_dev_v59.py`, reads each one from a `KVC_<NAME>` environment variable.

**Selection**

| Parameter | Value | Meaning |
| --- | --- | --- |
| `KEEP` | 0.20 | Global fraction of (layer, kv-head, token) entries kept |
| `CHUNK` | 2048 | KVzip reconstruction chunk length |
| `ADAPT_TAU` / `ADAPT_FLOOR` | 0.006 / 0.03 | Adaptive keep for repetitive contexts |
| `N_SINK` | 4 | Leading positions always kept |
| `COMP` | 0.3 | Compensation copies per dropped entry |
| `STRUCT_COMP` | 1.0 | Compensation factor for format-matched items |
| `COMPQ_S` | 1 | int8 compensation values for format-matched items |

**Format-aware rules**

| Parameter | Value | Meaning |
| --- | --- | --- |
| `STRUCT` / `STRUCT_R` | 1 / 0.01 | Format-aware keep on; non-forced entries keep 1% |
| `STRUCT_HEAD` | 24 | Leading instruction tokens always kept |
| `STRUCT_MAXF` | 0.25 | Fall back to the generic path if forced spans exceed 25% |
| `NEEDLE_H` | 0.5 | Needle spans kept in the top 50% of (layer, kv-head) rows |
| `TPL` / `TPL_MIN` / `TPL_REST` | 1 / 32 / 1 | Template KV on; minimum match 32 tokens; rest chosen inside the template region |
| `RW_LIST` / `RW_LIST_KEEP` | 1 / 0.22 | List rewrite on; rewritten lists keep 22% |

**Coding**

| Parameter | Value | Meaning |
| --- | --- | --- |
| `PRED` | 1 | Cross-layer V→V and V→K residual prediction |
| `RMASK` | 1 | Keep mask coded as binary rANS |
| `CTX2` | 1 | 2-class lossless context coding |
| `PACK` | 1 | Single-tensor lzma container |
| `DZ` | 0.5 | Plain rounding (no dead zone) |

**Per-layer quantization steps** (PCA domain; 36 layers, layer 0 first)

```
K: 3 4 4 8 4 4 4 2.5 8 8 8 4 4 2.5 4 4 1 8 1.5 2 4 2 4 2.5 2.5 2.5 2 4 5 4 6 4 5 4 2.5 8
V: 1 1 1 1 1 1 1.5 1.5 2.5 2 4 2 2 1 4 1.5 4 3 4 4 4 2 4 6 5 8 3 8 8 8 8 8 8 8 8 8
```

Value steps are fine in early layers and coarse in late layers. Key steps vary much more from layer to layer, following the measured sensitivity.

---

## 4. Data

All local evaluation uses **public data**. The grader's online test set is hidden.

| Source | Link | Used for |
| --- | --- | --- |
| RULER [[RULER]](#references), KVPress release (4k / 8k / 16k, 13 task types) | [simonjegou/ruler](https://huggingface.co/datasets/simonjegou/ruler) · [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress) | All main splits |
| LongBench / LongBench-E [[LongBench]](#references) | [THUDM/LongBench](https://github.com/THUDM/LongBench) | Out-of-distribution real-text QA |
| WikiText-2 | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) | PCA calibration only |

**Splits** (disjoint by source id; built with `kvh/make_*.py`)

| Split | Items | Source | Purpose |
| --- | --- | --- | --- |
| `calib` | 27 | RULER | Per-layer sensitivity for step allocation |
| `quick` | 26 | RULER | Smoke tests |
| `dev` | 56 | RULER | Tuning. No other split was used for tuning |
| `holdout` | 82 | RULER | Candidate screening |
| `final` | 54 | RULER, separate seed | Untouched pre-submission check |
| `mk2a` / `mk2b` / `mk2p` | 30 each | RULER multikey-2, original + reformatted | List-rewrite checks |
| `lb30` | 30 | LongBench-E (HotpotQA, MultiFieldQA-en) | Real-text QA |
| `lbx` | 48 | LongBench (2WikiMQA, MuSiQue, HotpotQA, MultiFieldQA-en, Qasper) | Real-text QA |

**Samples in this repo** (`data/samples/`, one item per task type, shortest available):

- `ruler_dev_one_per_task.jsonl`: 13 RULER items, one for each task: niah_single_1/2/3, niah_multikey_1/2/3, niah_multivalue, niah_multiquery, vt, cwe, fwe, qa_1, qa_2.
- `longbench_one_per_task.jsonl`: 5 LongBench items (2WikiMQA, HotpotQA, MultiFieldQA-en, MuSiQue, Qasper).

Each line has the fields `context`, `question`, `answer`, `task`, `max_new_tokens`, `n_tokens` and `src`. The harness feeds `context` before compression and `question` after decompression, matching the grader.

---

## 5. Validation

The local harness (`kvh/core.py`, `kvh/sweep.py`) mirrors the grader exactly:
1. Prefill only the chat prefix and the context.
2. Run `compress()` → `torch.save` → `decompress()`.
3. Only then feed the question and generate from the restored cache, with the official per-task `max_new_tokens` and string-match scoring.

The harness was checked against the leaderboard: sub2 scored 98.3 locally and 98.29 online.

**Gates before every submission**

1. **Frozen copy.** `kvh/make_sub.py` hard-codes every tunable and removes all environment reads. `kvh/check_identical.py` confirms that the frozen copy reconstructs bit-identical KV to the development version.
2. **Precheck.** `kvh/precheck.py` emulates the grader:
   - only allowed imports;
   - a 29 GB memory cap, below the 5090's 32 GB;
   - per-item time ≤ 30 s on our A6000, half the official limit;
   - the longest 16k items included.

   The final version peaks at 24.7 s and 22.6 GB.
3. **Lossless-change guard.** A change meant to be lossless (packing, entropy coding) must reconstruct bit-identical KV to the previous submission. Only the size may differ.
4. **Held-out quality.** Run holdout and final, plus the list and LongBench splits for changes that touch those item types.
5. **Noise-perturbed holdout** (`kvh/sweep.py --perturb 0.0039`).
   - Both the prefill KV and the restored KV get one bf16-ulp of relative noise. This imitates the numeric difference between our A6000 and the grader's RTX 5090.
   - It tracked online scores better than plain holdout:

| Submission | Plain holdout | Perturbed holdout | Online |
| --- | --- | --- | --- |
| sub9 | — | 94.2 | 94.59 |
| sub10 (#616) | 99.6 | 96.6 | 96.26 |
| kmvs20 (#504) | 95.0 | 95.1 | 97.89 |

6. **Ratio projection.** For each item type, compare dev bytes against the previous online submission, then scale. This predicted online ratios within about 1–2%: the final version was projected at 248× and scored 250.15×.

**Final version, local results**

| Split | Score |
| --- | --- |
| holdout, needle-type items | 29.75 / 30 |
| dev, needle-type items | 20 / 20 |
| final, needle-type items | 20 / 20 |
| mk2 lists (3 splits × 30) | 90 / 90 |
| QA items | Bit-identical reconstruction to the previous passing submission |

---

## 6. Repository layout

| Path | Contents |
| --- | --- |
| `solution/compress.py` | Final submission. All parameters frozen; needs `assets.pt` next to it |
| `solution/compress_dev_v59.py` | Development version; every parameter can be overridden with `KVC_*` environment variables |
| `kvh/` | Tooling:<br>• harness: `core.py`, `sweep.py`<br>• checks: `precheck.py`, `check_identical.py`, `make_sub.py`<br>• calibration: `calibrate.py`, `observe_sens.py`, `alloc*.py`<br>• rANS prototypes<br>• dataset builders: `make_dev.py`, `make_holdout.py`, `make_lbx.py`, …<br>• analysis probes |
| `scripts/` | • `build_sub.sh`: freeze + precheck + identity checks<br>• `validate_sub.sh`: run all validation splits<br>• `E_sub*.env`: per-submission configs<br>• `patch_v40.py` … `patch_v59.py`: the source patches that built each version |
| `data/samples/` | Small public data samples (§4) |
| `EXPERIMENTS.md` | Experiment log: every stage with its numbers, ablations, negative results and calibration to the leaderboard |

Environment:
- Development on 1× NVIDIA RTX A6000 (48 GB); grading on an RTX 5090 (32 GB).
- Python, PyTorch, transformers and Triton; see `scripts/setup.sh`.

---

## References

**Model and benchmarks**

- **[Qwen3]** Qwen Team. *Qwen3 Technical Report.* 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
- **[RULER]** C.-P. Hsieh et al. *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM 2024. [arXiv:2404.06654](https://arxiv.org/abs/2404.06654) · [code](https://github.com/NVIDIA/RULER)
- **[LongBench]** Y. Bai et al. *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.* ACL 2024. [arXiv:2308.14508](https://arxiv.org/abs/2308.14508) · [code](https://github.com/THUDM/LongBench)
- **[KVPress]** NVIDIA. *kvpress: LLM KV cache compression made easy.* [github.com/NVIDIA/kvpress](https://github.com/NVIDIA/kvpress)

**Token selection (eviction)**

- **[KVzip]** J.-H. Kim et al. *KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction.* NeurIPS 2025. [arXiv:2505.23416](https://arxiv.org/abs/2505.23416) · [code](https://github.com/snu-mllab/KVzip) — **basis of our importance score**
- **[SnapKV]** Y. Li et al. *SnapKV: LLM Knows What You Are Looking for Before Generation.* NeurIPS 2024. [arXiv:2404.14469](https://arxiv.org/abs/2404.14469)
- **[H2O]** Z. Zhang et al. *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS 2023. [arXiv:2306.14048](https://arxiv.org/abs/2306.14048)
- **[StreamingLLM]** G. Xiao et al. *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
- **[Ada-KV]** Y. Feng et al. *Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference.* [arXiv:2407.11550](https://arxiv.org/abs/2407.11550)
- **[Compactor]** V. Chari, B. Van Durme. *Compactor: Calibrated Query-Agnostic KV Cache Compression with Approximate Leverage Scores.* [arXiv:2507.08143](https://arxiv.org/abs/2507.08143)
- **[D2O]** Z. Wan et al. *D2O: Dynamic Discriminative Operations for Efficient Long-Context Inference of Large Language Models.* [arXiv:2406.13035](https://arxiv.org/abs/2406.13035)
- **[KVMerger]** Z. Wang et al. *Model Tells You Where to Merge: Adaptive KV Cache Merging for LLMs on Long-Context Tasks.* [arXiv:2407.08454](https://arxiv.org/abs/2407.08454)

**Cache compaction and repair**

- **[AM]** A. Zweiger, X. Fu, H. Guo, Y. Kim. *Fast KV Compaction via Attention Matching.* 2026. [arXiv:2602.16284](https://arxiv.org/abs/2602.16284) · [code](https://github.com/adamzweiger/compaction)
- **[RestoreKV]** *RestoreKV: Recovering Full-Cache Behavior Under Aggressive Query-Agnostic KV Cache Eviction.* 2026. [arXiv:2608.01247](https://arxiv.org/abs/2608.01247) · [code](https://github.com/cvsp-lab/RestoreKV)

**Quantization, low-rank and cross-layer**

- **[KIVI]** Z. Liu et al. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024. [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
- **[Palu]** C.-C. Chang et al. *Palu: Compressing KV-Cache with Low-Rank Projection.* ICLR 2025. [arXiv:2407.21118](https://arxiv.org/abs/2407.21118)
- **[MiniCache]** A. Liu et al. *MiniCache: KV Cache Compression in Depth Dimension for Large Language Models.* NeurIPS 2024. [arXiv:2405.14366](https://arxiv.org/abs/2405.14366)

**Entropy coding**

- **[ANS]** J. Duda. *Asymmetric numeral systems: entropy coding combining speed of Huffman coding with compression rate of arithmetic coding.* 2013. [arXiv:1311.2540](https://arxiv.org/abs/1311.2540)
