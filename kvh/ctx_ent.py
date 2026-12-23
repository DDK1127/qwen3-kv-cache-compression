"""Two quick feasibility checks on the real quantized symbols of a v14 config (no change to the codec):

1. Energy-context entropy coding: would coding PCA dims 16..127 of each (layer, K/V, head, token) with a PMF chosen by the
   token's energy E = sum |q| over dims 0..15 (8 buckets) beat the per-stream marginal PMF? Both are estimated with
   2-fold cross-validation (fit on even tokens, cost on odd, and vice versa); the conditional PMF backs off to the marginal.
2. Cross-layer keep overlap: for a kept (layer l, head h, token t), how often was t kept in layer l-1 (same head / any head)?
   The V predictor reads all 8 heads of layer l-1 at position t, with zeros where they were dropped.
  python -m kvh.ctx_ent --cfg "KVC_KEEP=0.20 ..." --n 6
"""
import argparse
import math

import torch

from kvh import core
from kvh.sweep import load_mod

A = 15                       # symbols clamped to [-A, A] for the PMF estimate (escapes are rare at these rates)
NS = 2 * A + 1
EDGES = torch.tensor([0, 1, 2, 4, 7, 12, 20])   # E buckets: 0 | 1 | 2-3 | 4-6 | 7-11 | 12-19 | >=20  (+1 for >=20 -> 8 total)
NB = len(EDGES) + 1
ALPHA = 8.0                  # backoff strength toward the marginal


def cv_bits(sym, ctx, nctx, valid, split):
    """sym [R, N] in 0..NS-1, ctx [R, N] in 0..nctx-1 -> total bits (2-fold CV), conditional and marginal."""
    R = sym.shape[0]
    tot_c = tot_m = 0.0
    for fit in (0, 1):
        tr = valid & (split == fit)
        te = valid & (split != fit)
        idx_m = torch.arange(R, device=sym.device)[:, None] * NS + sym
        cm = torch.zeros(R * NS, device=sym.device).index_add_(0, idx_m[tr], torch.ones(int(tr.sum()), device=sym.device))
        cm = cm.view(R, NS) + 0.5
        pm = cm / cm.sum(1, keepdim=True)
        idx_c = (torch.arange(R, device=sym.device)[:, None] * nctx + ctx) * NS + sym
        cc = torch.zeros(R * nctx * NS, device=sym.device).index_add_(0, idx_c[tr], torch.ones(int(tr.sum()), device=sym.device))
        cc = cc.view(R, nctx, NS)
        pc = (cc + ALPHA * pm[:, None, :]) / (cc.sum(-1, keepdim=True) + ALPHA)
        r_idx = torch.arange(R, device=sym.device)[:, None].expand_as(sym)
        tot_m += float(-pm[r_idx[te], sym[te]].log2().sum())
        tot_c += float(-pc[r_idx[te], ctx[te], sym[te]].log2().sum())
    return tot_c, tot_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="subs/v14")
    ap.add_argument("--data", default="data/holdout.jsonl")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in a.cfg.split())
    model, tok = core.load_model()
    mod = load_mod(a.sub, env)
    comp = mod.KVCompressor(model, tok)
    data = core.load_jsonl(a.data)
    picks = sorted(range(len(data)), key=lambda i: data[i]["n_tokens"])
    picks = [picks[int(j * (len(picks) - 1) / max(1, a.n - 1))] for j in range(a.n)]   # spread over lengths
    acc = {"k": [0.0, 0.0, 0.0], "v": [0.0, 0.0, 0.0]}      # conditional bits (dims 16..), marginal bits (dims 16..), bits dims 0..15
    ov = {"same": [0, 0], "any": [0, 0], "heads": [0.0, 0]}
    orig_encode = mod.encode
    state = {}

    def enc_wrap(q, n):
        S, N = q.shape
        qq = q.to(torch.int64).clamp(-A, A) + A
        valid_all = torch.arange(N, device=q.device)[None, :] < n.to(q.device)[:, None]
        for b in range(S // 1024):
            kvn = "kv"[b % 2]
            Q = qq[b * 1024:(b + 1) * 1024].view(8, 128, N)
            V = valid_all[b * 1024:(b + 1) * 1024].view(8, 128, N)
            E = (Q[:, :16] - A).abs().sum(1)                                     # [8, N]
            ctx = torch.bucketize(E, EDGES.to(E.device), right=True)             # 0..NB-1
            ctx = ctx[:, None, :].expand(8, 112, N).reshape(-1, N)
            sym = Q[:, 16:].reshape(-1, N)
            val = V[:, 16:].reshape(-1, N)
            split = (torch.arange(N, device=q.device) % 2)[None, :].expand_as(sym)
            c, m = cv_bits(sym, ctx, NB, val, split)
            s0 = Q[:, :16].reshape(-1, N)
            v0 = V[:, :16].reshape(-1, N)
            _, m0 = cv_bits(s0, torch.zeros_like(s0), 1, v0, (torch.arange(N, device=q.device) % 2)[None, :].expand_as(s0))
            acc[kvn][0] += c
            acc[kvn][1] += m
            acc[kvn][2] += m0
        return orig_encode(q, n)

    mod.encode = enc_wrap
    orig_tier = comp._enc_tier

    def tier_wrap(kv, keep, mul):
        state["keep"] = keep
        return orig_tier(kv, keep, mul)

    comp._enc_tier = tier_wrap
    for i in picks:
        s = data[i]
        pre, _ = core.build_parts(tok, s)
        with torch.no_grad():
            kv, queries, _ = core.prefill(model, comp, pre)
            info = {"input_ids": pre, "context_length": pre.shape[1], "query_window": queries[0].shape[2], "_cache": {}}
            comp.compress(kv, queries, info)
        keep = state["keep"]                                                     # [L, 8, M] bool
        for l in range(1, keep.shape[0]):
            cur, prev = keep[l], keep[l - 1]
            ov["same"][0] += int((cur & prev).sum())
            ov["same"][1] += int(cur.sum())
            anyp = prev.any(0)[None, :].expand_as(cur)
            ov["any"][0] += int((cur & anyp).sum())
            ov["any"][1] += int(cur.sum())
            ov["heads"][0] += float((cur.float() * prev.float().sum(0)[None, :]).sum())
            ov["heads"][1] += int(cur.sum())
        print(f"[{i}] {s['task']:16s} T={pre.shape[1]:6d} keep={float(keep.float().mean()):.3f}", flush=True)
        del kv, queries
        torch.cuda.empty_cache()
    for kvn in "kv":
        c, m, m0 = acc[kvn]
        print(f"== {kvn.upper()}: dims16+ marginal {m / 8 / 1e6:.2f} MB -> energy-context {c / 8 / 1e6:.2f} MB "
              f"({100 * (1 - c / m):.1f}% of those dims); whole {kvn.upper()} saving {100 * (m - c) / (m + m0):.1f}%")
    print(f"== overlap: kept (l,h,t) also kept at (l-1,h,t): {ov['same'][0] / ov['same'][1]:.3f}; "
          f"at (l-1, any head, t): {ov['any'][0] / ov['any'][1]:.3f}; mean # of layer l-1 heads present: "
          f"{ov['heads'][0] / ov['heads'][1]:.2f} / 8")


if __name__ == "__main__":
    main()
