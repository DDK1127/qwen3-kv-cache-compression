"""Offline rate-distortion observation on CALIB samples (no generation):
 (1) dead-zone quantization: q = sign(z) * floor(|z|/s + 1 - theta), recon (|q| - delta) * s  vs plain rounding
 (2) temporal (DPCM) potential: entropy of q_t vs q_t - q_{t-1} per stream
Distortion is measured as weighted MSE in the transform domain (the PCA space is already importance-weighted),
summed with per-(layer, kind) sensitivity weights from observe_sens (KL per unit step^2) so that it tracks KL."""
import argparse
import math

import torch

from kvh import core

N_FIX = 3


def ent_rows(q):   # q [R, M] int -> total bits (empirical per-row entropy)
    M = q.shape[1]
    qq = q.clamp(-255, 255).long() + 255
    cnt = torch.zeros(q.shape[0], 511, device=q.device).scatter_add_(1, qq, torch.ones_like(qq, dtype=torch.float))
    p = cnt / M
    return float((-(p * torch.log2(p.clamp_min(1e-12))).sum(1) * M).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--maxtok", type=int, default=8500)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--sens", default="runs/obs_sens_calib.pt")
    a = ap.parse_args()
    model, tok = core.load_model()
    comp = core.load_submission("subs/v5", model, tok)
    sens = torch.load(a.sens)
    w = (sens["kl"][:, :, 0] / sens["steps"][0] ** 2).double()        # KL per unit (step^2) at step 2, [L,2]
    L = w.shape[0]
    samples = [s for s in core.load_jsonl(a.data) if s["n_tokens"] <= a.maxtok][:a.n]
    thetas = [0.5, 0.6, 0.7, 0.8]
    deltas = [0.0, 0.1, 0.2]
    steps = [1.5, 2.0, 2.5, 3.0, 4.0]
    R = {}
    D = {}
    dp = [0.0, 0.0]
    for s in samples:
        pre, _ = core.build_parts(tok, s)
        T = pre.shape[1]
        with torch.no_grad():
            kv, _, _ = core.prefill(model, comp, pre)
            pos = torch.arange(N_FIX, T, device="cuda")
            for li in range(L):
                k, v = kv[li]
                for kind in (0, 1):
                    if kind == 0:
                        X = comp._rope(k[0, :, N_FIX:].float(), pos, inverse=True)
                        z = comp._to_z("k", li, X)
                    else:
                        z = comp._to_z("v", li, v[0, :, N_FIX:].float())
                    zr = z.permute(0, 2, 1).reshape(-1, z.shape[1])         # [1024, M]
                    for st in steps:
                        u = zr / st
                        for th in thetas:
                            q = torch.sign(u) * torch.floor(u.abs() + 1 - th)
                            r = ent_rows(q)
                            for de in deltas:
                                rec = torch.sign(q) * (q.abs() - de).clamp_min(0) * st
                                d = float(((rec - zr) ** 2).mean()) * float(w[li, kind])
                                key = (st, th, de)
                                R[key] = R.get(key, 0.0) + r
                                D[key] = D.get(key, 0.0) + d
                    # DPCM potential at step 2: per row choose min(H(q), H(q_t - q_{t-1}))
                    q = torch.round(zr / 2.0)
                    dq = torch.diff(q, dim=1, prepend=q[:, :1])
                    hq, hd = _row_ent(q), _row_ent(dq)
                    dp[0] += float(hq.sum() * q.shape[1])
                    dp[1] += float(torch.minimum(hq, hd).sum() * q.shape[1])
            del kv
            torch.cuda.empty_cache()
        print(f"sample {s['task']} T={T} done", flush=True)
    base = (2.0, 0.5, 0.0)
    print(f"DPCM potential at step 2: {100 * (1 - dp[1] / dp[0]):.2f}% fewer bits (per-stream best of q / delta-q)")
    print("rate (rel. to plain rounding @ step 2) vs distortion (rel.):")
    rows = []
    for key in R:
        rows.append((R[key] / R[base], D[key] / D[base], key))
    rows.sort()
    # pareto front
    best = math.inf
    for r, d, key in rows:
        tag = "  <- plain" if key[1] == 0.5 and key[2] == 0.0 else ""
        if d < best:
            best = d
            print(f"  step={key[0]:<4} theta={key[1]:<4} delta={key[2]:<4} rate={r:.3f} dist={d:.3f}{tag}")
    for st in steps:
        print(f"  plain step={st}: rate={R[(st, 0.5, 0.0)] / R[base]:.3f} dist={D[(st, 0.5, 0.0)] / D[base]:.3f}")


def _row_ent(q):
    M = q.shape[1]
    qq = q.clamp(-255, 255).long() + 255
    cnt = torch.zeros(q.shape[0], 511, device=q.device).scatter_add_(1, qq, torch.ones_like(qq, dtype=torch.float))
    p = cnt / M
    return -(p * torch.log2(p.clamp_min(1e-12))).sum(1)


if __name__ == "__main__":
    main()
