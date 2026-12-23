"""Observation 5: how many bits would entropy coding save over fixed-length per-component codes?
For quantized transform coefficients q (v4 scheme, keep-all), per stream (layer, head, component):
  fixed   : ceil(log2(range+1)) bits/elem (current v4)
  entropy : empirical entropy of q within the stream (ideal adaptive, ignoring table cost)
  laplace : cross-entropy under a discretized Laplace with per-stream scale (mean |q|) -> realistic static model
usage: python -m kvh.observe5 N
"""
import sys, math, torch
from kvh import core
import importlib.util, os

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
model, tok = core.load_model()
spec = importlib.util.spec_from_file_location("v4", "subs/v4/compress.py")
v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
comp = v4.KVCompressor(model, tok)


class Dummy:
    query_window = 64


def lap_bits(q, step=1.0):
    # discretized Laplace centred at 0 with scale b = mean|q| (MLE), per row. q int [M, N]
    b = q.abs().float().mean(1, keepdim=True).clamp_min(0.05)
    x = q.float()
    cdf = lambda t: torch.where(t < 0, 0.5 * torch.exp(t / b), 1 - 0.5 * torch.exp(-t / b))
    p = (cdf(x + 0.5) - cdf(x - 0.5)).clamp_min(1e-9)
    return -torch.log2(p).sum()


def ent_bits(q):
    tot = 0.0
    qm = q - q.amin(1, keepdim=True)
    for r in range(q.shape[0]):
        c = torch.bincount(qm[r]).float()
        c = c[c > 0]; p = c / c.sum()
        tot += float(-(c * torch.log2(p)).sum())
    return tot


res = {}
for s in core.load_jsonl("data/dev.jsonl")[:N]:
    pre, feed = core.build_parts(tok, s)
    kv, _, _ = core.prefill(model, Dummy(), pre)
    T = pre.shape[1]
    pos = torch.arange(3, T, device="cuda")
    for step in (1.0, 2.0, 3.0):
        acc = res.setdefault(step, {"n": 0, "fixed": 0.0, "ent": 0.0, "lap": 0.0, "zero": 0.0})
        for li in (0, 9, 18, 27, 35):   # sample of layers
            k, v = kv[li]
            K = comp._rope(k[0, :, 3:].float(), pos, inverse=True)
            V = v[0, :, 3:].float()
            for kind, X in (("k", K), ("v", V)):
                z = torch.einsum("hde,hne->hnd", comp.T[kind][li], X - comp.mu[kind][li][:, None])
                q = torch.round(z / step).to(torch.int64).permute(0, 2, 1).reshape(-1, z.shape[1])
                rng = q.amax(1) - q.amin(1)
                acc["fixed"] += float(torch.ceil(torch.log2(rng.float() + 1)).sum() * q.shape[1])
                acc["ent"] += ent_bits(q)
                acc["lap"] += float(lap_bits(q))
                acc["zero"] += float((q == 0).float().sum())
                acc["n"] += q.numel()
                acc.setdefault("kind_" + kind, [0.0, 0])
                acc["kind_" + kind][0] += ent_bits(q); acc["kind_" + kind][1] += q.numel()
    print("done", s["task"], T, flush=True)
    del kv
    torch.cuda.empty_cache()

for step, a in res.items():
    n = a["n"]
    print(f"step={step}: bits/elem fixed={a['fixed']/n:.3f} entropy={a['ent']/n:.3f} laplace={a['lap']/n:.3f} "
          f"zero-frac={a['zero']/n:.2f} | entropy keys={a['kind_k'][0]/a['kind_k'][1]:.3f} values={a['kind_v'][0]/a['kind_v'][1]:.3f}"
          f" | ratio fixed≈{16/(a['fixed']/n):.1f}x  entropy≈{16/(a['ent']/n):.1f}x  laplace≈{16/(a['lap']/n):.1f}x")
