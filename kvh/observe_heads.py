"""Offline (CPU): under global top-k KVzip selection, how is the keep budget spread over (layer, head)?
  python -m kvh.observe_heads data/holdout.jsonl [keep=0.25]"""
import hashlib
import os
import sys

import torch
from transformers import AutoTokenizer

from kvh import core

N_FIX, CHUNK = 3, 2048
torch.Tensor.cuda = lambda self, *a, **k: self
data, keep = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
H = []
for i, s in enumerate(core.load_jsonl(data)):
    pre, _ = core.build_parts(tok, s)
    p = os.path.join("runs/zcache", "%s_%d.pt" % (hashlib.sha1(pre.numpy().tobytes()).hexdigest(), CHUNK))
    if not os.path.exists(p):
        continue
    sc = torch.load(p, map_location="cpu")[:, :, N_FIX:].float()
    sc[:, :, :1] = float("inf")
    flat = sc.flatten()
    k = int(round(keep * flat.numel()))
    thr = flat.kthvalue(flat.numel() - k + 1).values
    frac = (sc >= thr).float().mean(-1)          # [L, 8]
    H.append((s["task"], frac))
print(f"{len(H)} samples")
F = torch.stack([f for _, f in H])               # [S, L, 8]
m = F.mean(0)
print("per-layer mean kept fraction:", " ".join(f"{x:.2f}" for x in m.mean(1).tolist()))
for t in (0.01, 0.02, 0.05):
    print(f"heads with kept < {t:.0%}: mean over samples {float((F < t).float().mean()):.1%} of 288; "
          f"max per sample {int((F < t).flatten(1).sum(1).max())}")
print("min-kept head per layer (mean over samples):", " ".join(f"{x:.3f}" for x in F.min(2).values.mean(0).tolist()))
bt = {}
for t, f in H:
    bt.setdefault(t, []).append(float((f < 0.02).float().sum()))
print("heads <2% by task:", {t: round(sum(v) / len(v), 1) for t, v in sorted(bt.items())})
