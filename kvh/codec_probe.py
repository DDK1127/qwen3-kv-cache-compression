"""Head-room of the entropy coder / scalar quantiser (measurement only; items 11 and 12 of the plan).

Captures, inside the real compress() of a submission, every residual u (in step units) and its quantised value q, and
every rANS-coded row (q, n, coded length). Per row (layer, K/V, head, dim) over the kept tokens it reports
  coded      bytes actually written for the row payload (rANS), excluding per-row table parameters
  H_static   n * entropy of the row's empirical symbol distribution (best static per-row model, no table cost)
  H_ctx1     n * H(q_t | min(|q_{t-1}|, 2))  (previous kept token of the same row as context; item 11)
  R_slb      n * max(0, h_Laplace(u) - 0.5 log2(2 pi e D))  Shannon lower bound at the realised distortion D
             (no quantiser, scalar or vector, can do better at that distortion; item 12 head-room)
  python -m kvh.codec_probe --sub subs/v19 --data data/calib.jsonl --n 8 ENV=..
"""
import argparse
import math
import os

import torch

from kvh import core
from kvh.sweep import load_mod


def ent(counts):
    p = counts / counts.sum().clamp_min(1)
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("env", nargs="*")
    a = ap.parse_args()
    env = dict(x.split("=", 1) for x in a.env)
    model, tok = core.load_model()
    mod = load_mod(a.sub, env)
    core.seed_all(0)
    comp = mod.KVCompressor(model, tok)
    calls, rows = [], []
    rq0, enc0 = mod._rq, mod.encode

    def rq(u):
        q = rq0(u)
        calls.append((u.detach().float().cpu(), q.detach().cpu()))
        return q

    def encode(q, n):
        e = enc0(q, n)
        rows.append((q.detach().cpu(), n.detach().cpu(), e["len"].detach().cpu() if "len" in e else None))
        return e

    mod._rq, mod.encode = rq, encode
    tot = {"coded": 0.0, "H_static": 0.0, "H_ctx1": 0.0, "R_slb": 0.0, "syms": 0, "D": 0.0}
    try:
        for s in [x for x in core.load_jsonl(a.data)][: a.n]:
            pre, _ = core.build_parts(tok, s)
            kv, queries, _ = core.prefill(model, comp, pre)
            info = {"input_ids": pre, "context_length": pre.shape[1], "query_window": queries[0].shape[2]}
            calls.clear(); rows.clear()
            with torch.no_grad():
                comp.compress(kv, queries, info)
            # rows: per encode() call, q [S, N] with S = layers_in_group * (K rows 1024 + V rows 1024)
            item = {k: 0.0 for k in tot}
            for q, n, ln in rows:
                if q.shape[0] % 1024 or ln is None:
                    continue                                  # mask / tier maps
                for r in range(q.shape[0]):
                    nr = int(n[r])
                    if nr <= 1:
                        continue
                    x = q[r, :nr].long()
                    v, c = x.unique(return_counts=True)
                    item["H_static"] += nr * ent(c.float())
                    ctx = x[:-1].abs().clamp(max=2)
                    hc = 0.0
                    for cv in range(3):
                        sel = x[1:][ctx == cv]
                        if sel.numel():
                            _, cc = sel.unique(return_counts=True)
                            hc += sel.numel() * ent(cc.float())
                    item["H_ctx1"] += hc + ent(c.float())          # first symbol ~ static
                    item["coded"] += 8.0 * float(ln[r])
                    item["syms"] += nr
            # distortion + Shannon lower bound from the captured residuals (one rq call per K or V of a layer)
            for u, q in calls:
                # u, q [8, Nmax, 128]; padded slots have u == 0 -> q == 0 and contribute nothing
                ro = float(getattr(mod, "RO", 0.0))
                rec = torch.sign(q.float()) * (q.float().abs() - ro).clamp_min(0)
                for h in range(u.shape[0]):
                    uh, rh = u[h], rec[h]                          # [Nmax, 128]
                    keep = uh.abs().sum(1) > 0
                    if keep.sum() < 2:
                        continue
                    uh, rh = uh[keep], rh[keep]
                    nr = uh.shape[0]
                    d = ((uh - rh) ** 2).mean(0).clamp_min(1e-6)    # per dim
                    b = (uh - uh.median(0).values).abs().mean(0).clamp_min(1e-6)
                    h_lap = torch.log2(2 * math.e * b)
                    r = (h_lap - 0.5 * torch.log2(2 * math.pi * math.e * d)).clamp_min(0)
                    item["R_slb"] += float(nr * r.sum())
                    item["D"] += float(((uh - rh) ** 2).sum())
            for k in tot:
                tot[k] += item[k]
            print("%-16s T=%6d coded %8.0f B  H_static %6.3f  H_ctx1 %6.3f  R_slb %6.3f  (x coded)" % (
                s["task"], pre.shape[1], item["coded"] / 8, item["H_static"] / max(1, item["coded"]),
                item["H_ctx1"] / max(1, item["coded"]), item["R_slb"] / max(1, item["coded"])), flush=True)
            del kv, queries
            torch.cuda.empty_cache()
    finally:
        mod._rq, mod.encode = rq0, enc0
    c = max(1.0, tot["coded"])
    print("\nTOTAL payload %.0f KB, %.3f bits/symbol" % (c / 8 / 1024, c / max(1, tot["syms"])))
    print("  best static per-row model : x%.3f of coded  (coder/table-model inefficiency)" % (tot["H_static"] / c))
    print("  + previous-symbol context : x%.3f of coded  (item 11 ideal, no table cost)" % (tot["H_ctx1"] / c))
    print("  Shannon lower bound @ D   : x%.3f of coded  (item 12 head-room bound for any quantiser)" % (tot["R_slb"] / c))


if __name__ == "__main__":
    main()
