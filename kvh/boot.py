"""Bootstrap P(perf<95) for a 30-item board from pooled per-item (score, ref) of dev+holdout logs.
  python -m kvh.boot TAG LOG1 [LOG2 ...]   (TAG = sweep config tag; logs parsed for '[TAG] i task ... score=s/r')"""
import re
import sys

import torch

tag, logs = sys.argv[1], sys.argv[2:]
S, R = [], []
for lg in logs:
    for l in open(lg):
        m = re.match(r"\[(\w+)\]\s+\d+\s+\S+\s+ratio=\s*[\d.]+\s+score=([\d.]+)/([\d.]+)", l)
        if m and m.group(1) == tag:
            S.append(float(m.group(2))); R.append(float(m.group(3)))
S, R = torch.tensor(S), torch.tensor(R)
g = torch.Generator().manual_seed(0)
idx = torch.randint(0, len(S), (200000, 30), generator=g)
perf = 100 * S[idx].sum(1) / R[idx].sum(1).clamp_min(1e-9)
strict = 100 * (R - (R - S).clamp_min(0))
perf_s = 100 * torch.minimum(S, R)[idx].sum(1) / R[idx].sum(1).clamp_min(1e-9)
print(f"{tag}: n={len(S)} pooled perf={100 * S.sum() / R.sum():.1f} strict={100 * torch.minimum(S, R).sum() / R.sum():.1f} | "
      f"30-item board: median {perf.median():.1f}, P(<95)={100 * (perf < 95).float().mean():.1f}%, "
      f"P(<98)={100 * (perf < 98).float().mean():.1f}% | strict-scored: P(<95)={100 * (perf_s < 95).float().mean():.1f}%")
