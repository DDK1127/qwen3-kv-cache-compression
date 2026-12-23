"""How predictable are K_l / V_l (z-space, step-normalized, kmvs steps) from other already-decodable tensors?

Ridge regression per layer, fit on even tokens / evaluate on odd tokens, all heads jointly (full rank = upper bound).
Inputs are quantized-then-dequantized (open-loop proxy of the decoder's reconstructions). Reports explained variance
of the step-normalized target and the high-rate bit saving estimate 0.5*log2(1/(1-R2)) per element.
  python -m kvh.pred_r2 --sub subs/v14 --n 3 --steps runs/steps_kmvs.pt
"""
import argparse
import math

import torch

from kvh import core
from kvh.sweep import load_mod

PREDICTORS = {
    "V": [("V[l-1]", ("V", -1)), ("K[l]", ("K", 0)), ("V[l-1]+K[l]", ("V", -1), ("K", 0)),
          ("V[l-1]+K[l]+K[l-1]", ("V", -1), ("K", 0), ("K", -1))],
    "K": [("V[l] (now)", ("V", 0)), ("K[l-1]", ("K", -1)), ("K[l-1]+V[l]", ("K", -1), ("V", 0))],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="subs/v14")
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--steps", default="runs/steps_kmvs.pt")
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    mod = load_mod(a.sub, {})
    model, tok = core.load_model()
    comp = mod.KVCompressor(model, tok)
    steps = torch.load(a.steps).float().cuda()                                   # [L,2]
    L = steps.shape[0]
    # accumulate per layer, per kind, per predictor: X'X, X'Y, Y'Y on train tokens; store eval stats after fit per sample
    stats = {}
    samples = core.load_jsonl(a.data)
    samples = samples[::max(1, len(samples) // a.n)][:a.n]
    for si, s in enumerate(samples):
        pre, _ = core.build_parts(tok, s)
        T = pre.shape[1]
        with torch.no_grad():
            kv, _, _ = core.prefill(model, comp, pre)
            pos = torch.arange(mod.N_FIX, T, device="cuda")[None].expand(8, -1)
            M = T - mod.N_FIX
            tr, ev = torch.arange(0, M, 2, device="cuda"), torch.arange(1, M, 2, device="cuda")
            Z = {}
            for li in range(L):                     # rolling: keep only layers li-1 and li (memory)
                k, v = kv[li]
                K = comp._rope(k[0, :, mod.N_FIX:].float(), pos, inverse=True)
                zk, zv = comp._to_z("k", li, K), comp._to_z("v", li, v[0, :, mod.N_FIX:].float())   # [8,M,128]
                sk, sv = float(steps[li, 0]), float(steps[li, 1])
                Z[("K", 0)] = ((zk / sk).permute(1, 0, 2).reshape(M, 1024), (torch.round(zk / sk) * sk).permute(1, 0, 2).reshape(M, 1024))
                Z[("V", 0)] = ((zv / sv).permute(1, 0, 2).reshape(M, 1024), (torch.round(zv / sv) * sv).permute(1, 0, 2).reshape(M, 1024))
                del K, zk, zv
                if li >= 1:
                    for kind, preds in PREDICTORS.items():
                        y = Z[(kind, 0)][0]
                        for name, *srcs in preds:
                            X = torch.cat([Z[(sk_, off)][1] for sk_, off in srcs] + [torch.ones(M, 1, device="cuda")], 1)
                            A = X[tr].T @ X[tr] + a.lam * torch.eye(X.shape[1], device="cuda")
                            W = torch.linalg.solve(A, X[tr].T @ y[tr])
                            r = y[ev] - X[ev] @ W
                            d = stats.setdefault((kind, name), [0.0, 0.0, 0.0])
                            d[0] += float((r ** 2).sum()); d[1] += float(((y[ev] - y[ev].mean(0)) ** 2).sum()); d[2] += float((y[ev] ** 2).sum())
                            del X, A, W, r
                Z[("K", -1)], Z[("V", -1)] = Z[("K", 0)], Z[("V", 0)]
            del kv, Z
        print(f"[{si}] {s['task']} T={T}", flush=True)
        torch.cuda.empty_cache()
    for kind in ("V", "K"):
        print(f"== target {kind} (step-normalized, layers 1..{L - 1}):")
        for name, *_ in PREDICTORS[kind]:
            res, var, energy = stats[(kind, name)]
            r2 = 1 - res / var
            print(f"   from {name:20s}: R2 {r2:6.3f}  residual/raw-energy {res / energy:6.3f}  "
                  f"~bit saving (high-rate) {0.5 * math.log2(energy / res):5.2f} bits/elem")


if __name__ == "__main__":
    main()
