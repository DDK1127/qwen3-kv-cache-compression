"""Fit the previous-layer K predictor (K_{l-1} -> residual of K_l after the V_l predictor), closed-loop.

Runs the real encoder (subs/v17 or any sub with the _kcap hook, given env) on calibration texts and accumulates, per layer and head, the normal
equations of  R_h ~ X_h W_h  where X_h = reconstructed z-space K of layer l-1 (all 8 heads, zeros where not kept)
at the positions kept by head h, and R_h = z-space K_l minus the existing V_l-based prediction. A shared rank-r
input projection P (like vk_in) and per-head outputs Q_h (like vk_out) are then fitted:
  P = A^-1/2 U_r  with U_r the top-r left singular vectors of A^1/2 [W_1..W_8]   (A = mean_h A_h)
  Q_h = (P^T A_h P + lam I)^-1 P^T B_h
Eval items report the step-normalised residual energy before / after (closed-loop inputs, open-loop prediction).
Writes <out> = copy of the sub's assets + kk_in [L-1,1024,r], kk_out [L-1,8,r,128] (fp16).
  python -m kvh.fit_kk --sub subs/v17 --out runs/assets_kk64.pt --rank 64 --n_train 20 \
      --env "KVC_KEEP=0.20 KVC_STEPS=runs/steps_kmvs.pt KVC_ADAPT_TAU=0.006 KVC_PRED=1 KVC_RMASK=1"
"""
import argparse
import os

import torch

from kvh import core
from kvh.sweep import load_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="subs/v17")
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--env", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, nargs="+", default=[64])
    ap.add_argument("--n_train", type=int, default=20)
    ap.add_argument("--lam", type=float, default=1e-3)
    a = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in a.env.split())
    env["KVC_KK"] = "0"
    samples = core.load_jsonl(a.data)
    model, tok = core.load_model()
    mod = load_mod(a.sub, env)
    comp = mod.KVCompressor(model, tok)
    L = model.config.num_hidden_layers
    A = torch.zeros(L, 8, 1024, 1024, device="cuda", dtype=torch.float64)
    B = torch.zeros(L, 8, 1024, 128, device="cuda", dtype=torch.float64)
    stepk = torch.tensor([comp._step(l, 0, 1.0) for l in range(L)], dtype=torch.float64)
    mode = {"train": True, "fit": None}
    ev = {r: [torch.zeros(L, dtype=torch.float64), torch.zeros(L, dtype=torch.float64)] for r in a.rank}

    def cap(li, X, R, vslot):
        m = vslot[:, :, None].to(X.dtype)
        X, R = (X * m).double(), (R * m).double() / stepk[li]
        if mode["train"]:
            A[li] += torch.einsum("hnm,hnk->hmk", X, X)
            B[li] += torch.einsum("hnm,hnk->hmk", X, R)
        else:
            for r, (P, Q) in mode["fit"].items():
                Rh = R - torch.einsum("hnm,mr,hro->hno", X, P[li - 1].double(), Q[li - 1].double()) * vslot[:, :, None]
                ev[r][0][li] += float((R ** 2).sum())
                ev[r][1][li] += float((Rh ** 2).sum())

    comp._kcap = cap

    def run(items, tag):
        for i, s in items:
            pre_ids, _ = core.build_parts(tok, s)
            kv, queries, _ = core.prefill(model, comp, pre_ids)
            info = {"input_ids": pre_ids, "context_length": pre_ids.shape[1], "query_window": queries[0].shape[2]}
            with torch.no_grad():
                comp.compress(kv, queries, info)
            del kv, queries
            torch.cuda.empty_cache()
            print(f"[{tag}] {i} {s['task']} T={pre_ids.shape[1]}", flush=True)

    items = list(enumerate(samples))
    run(items[: a.n_train], "train")

    fits = {}
    for r in a.rank:
        P_all = torch.zeros(L - 1, 1024, r, dtype=torch.float64)
        Q_all = torch.zeros(L - 1, 8, r, 128, dtype=torch.float64)
        for li in range(1, L):
            Ah, Bh = A[li], B[li]
            tr = Ah.diagonal(dim1=-2, dim2=-1).sum(-1).mean() / 1024
            I = torch.eye(1024, device="cuda", dtype=torch.float64)
            W = torch.linalg.solve(Ah + a.lam * tr * I, Bh)                              # [8,1024,128]
            Am = Ah.mean(0) + 1e-6 * tr * I
            e, U = torch.linalg.eigh(Am)
            e = e.clamp_min(1e-9 * float(e.max()))
            Ah12, Ahm12 = (U * e.sqrt()) @ U.T, (U * e.rsqrt()) @ U.T
            Z = Ah12 @ W.permute(1, 0, 2).reshape(1024, 8 * 128)
            Ur = torch.linalg.svd(Z, full_matrices=False).U[:, :r]
            P = Ahm12 @ Ur                                                                # [1024,r]
            PAP = torch.einsum("mr,hmk,ks->hrs", P, Ah, P)
            tr2 = PAP.diagonal(dim1=-2, dim2=-1).sum(-1).mean() / r
            Q = torch.linalg.solve(PAP + a.lam * tr2 * torch.eye(r, device="cuda", dtype=torch.float64), P.T @ Bh)
            P_all[li - 1], Q_all[li - 1] = P.cpu(), Q.cpu()
        fits[r] = (P_all.float().cuda(), Q_all.float().cuda())
    del A, B
    mode["train"], mode["fit"] = False, fits
    run(items[a.n_train:], "eval")
    for r in a.rank:
        b, f = ev[r]
        tot = float(b.sum()), float(f.sum())
        print(f"== rank {r}: step-normalised K residual energy {tot[0]:.4g} -> {tot[1]:.4g} "
              f"(x{tot[1] / max(1e-12, tot[0]):.3f});  per layer: "
              + " ".join(f"{float(f[l] / max(1e-12, b[l])):.2f}" for l in range(1, L)))
    src = torch.load(os.path.join(a.sub, "assets.pt"), map_location="cpu", weights_only=True)
    for r in a.rank:
        out = dict(src)
        out["kk_in"], out["kk_out"] = fits[r][0].half().cpu(), fits[r][1].half().cpu()
        path = a.out.replace(".pt", f"_r{r}.pt")
        torch.save(out, path)
        print("wrote", path, "%.1f MiB" % (os.path.getsize(path) / 2 ** 20))


if __name__ == "__main__":
    main()
