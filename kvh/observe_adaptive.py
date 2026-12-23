"""Offline (CPU): how would an ABSOLUTE KVzip-score threshold distribute the keep budget across samples/tasks?
Uses cached KVzip scores (runs/zcache, keyed by sha1 of the prefix ids). Compares, at the same overall budget
(byte-weighted, i.e. weighted by context length like the official ratio), fixed per-sample keep vs a global threshold.
  python -m kvh.observe_adaptive data/dev.jsonl [budget=0.25]"""
import hashlib
import os
import sys

import torch
from transformers import AutoTokenizer

from kvh import core

N_FIX, CHUNK = 3, 2048
torch.Tensor.cuda = lambda self, *a, **k: self   # CPU-only analysis: build_parts moves ids to cuda
data, budget = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
rows = []
for i, s in enumerate(core.load_jsonl(data)):
    pre, _ = core.build_parts(tok, s)
    ids = pre[:, :pre.shape[1]]
    p = os.path.join("runs/zcache", "%s_%d.pt" % (hashlib.sha1(ids.numpy().tobytes()).hexdigest(), CHUNK))
    if not os.path.exists(p):
        continue
    sc = torch.load(p, map_location="cpu")[:, :, N_FIX:].float()
    rows.append((i, s["task"], sc.shape[-1], sc.flatten()))
print(f"{len(rows)} samples with cached scores")
allv = torch.cat([r[3] for r in rows])
for b in (budget, 0.20, 0.15):
    thr = allv.kthvalue(allv.numel() - int(b * allv.numel()) + 1).values   # global threshold, same total kept entries
    per = [(t, n, float((r >= thr).float().mean())) for _, t, n, r in rows]
    bytes_fixed = sum(n * b for _, n, _ in per)
    bytes_thr = sum(n * k for _, n, k in per)
    print(f"\n== budget {b:.2f}: threshold {float(thr):.3g}; kept entries thr/fixed = {bytes_thr / bytes_fixed:.3f}")
    bytask = {}
    for t, n, k in per:
        bytask.setdefault(t, []).append((n, k))
    for t, v in sorted(bytask.items()):
        ks = [k for _, k in v]
        print(f"  {t:18s} keep min/mean/max {min(ks):.3f} {sum(ks) / len(ks):.3f} {max(ks):.3f}   "
              f"by length: " + " ".join(f"{n // 1000}k:{k:.2f}" for n, k in sorted(v)))

# ---- rule: keep_i = min(KEEP, max(frac_i(tau), FLOOR)) -> only "easy / repetitive" contexts go below KEEP
print("\n== capped rule keep_i = min(0.25, max(frac_i(tau), 0.03)): per-task keep and overall byte saving")
for tau in (0.004, 0.006, 0.008, 0.010, 0.0125, 0.015):
    keep = {}
    tot_fixed = tot_rule = 0
    for _, t, n, r in rows:
        k = min(0.25, max(float((r >= tau).float().mean()), 0.03))
        keep.setdefault(t, []).append(k)
        tot_fixed += n * 0.25
        tot_rule += n * k
    below = {t: round(sum(v) / len(v), 3) for t, v in sorted(keep.items()) if min(v) < 0.2499}
    print(f"tau={tau:<7} kept entries rule/fixed = {tot_rule / tot_fixed:.3f}  tasks below 25%: {below}")
