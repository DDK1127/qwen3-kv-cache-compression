"""Per-component step allocation from observe_fisher output (Fisher-weighted MSE ~ 2nd-order KL, Lagrangian RD).
D_d(s) = (sum_t g_d^2 / n_d) * mse_d(s)  ;  R_d(s) = empirical bits.  Writes runs/steps2_<tag>.pt  [L,2,8,128]."""
import sys

import torch


def main(path="runs/obs_fisher.pt", smin="0.75", smax="12"):
    o = torch.load(path)
    grid = torch.tensor(o["grid"], dtype=torch.float64)
    F = o["fisher"].double()                                          # [L,2,8,128]
    cnt = o["cnt_tok"].double()                                       # [L,8]
    n = cnt[:, None, :, None].clamp_min(1)
    w = F / n                                                         # mean squared gradient per token
    R = o["bits"].double()                                            # [L,2,8,128,G]
    D = w[..., None] * o["mse"].double()                              # [L,2,8,128,G]
    allowed = (grid >= float(smin)) & (grid <= float(smax))
    big = torch.where(allowed, 0.0, float("inf"))
    g2 = int((grid - 2.0).abs().argmin())
    R2, D2 = float(R[..., g2].sum()), float(D[..., g2].sum())
    L = F.shape[0]
    print(f"uniform step 2: bits {R2 / 8:.0f} B, D {D2:.4g}")
    lay = w.sum((2, 3))
    print("Fisher mass by kind: K %.3g  V %.3g" % (float(lay[:, 0].sum()), float(lay[:, 1].sum())))
    # Fisher-measured distortion / rate of the per-layer tables we already validated (safe = holdout 101.3)
    ref = {}
    for tag in ("safe", "s7", "mid", "eq"):
        try:
            st = torch.load(f"runs/steps_{tag}.pt").double()             # [L,2]
        except FileNotFoundError:
            continue
        gi = (grid[None, None, :] - st[..., None]).abs().argmin(-1)       # [L,2]
        gi = gi[:, :, None, None, None].expand(L, 2, 8, 128, 1)
        ref[tag] = (float(R.gather(-1, gi).sum()), float(D.gather(-1, gi).sum()))
        print(f"per-layer {tag:4s}: bits {ref[tag][0] / R2:.3f}x of uniform-2, Fisher-D {ref[tag][1] / D2:.3f}x of uniform-2")
    wm = w.mean(-1, keepdim=True)
    variants = {"": w, "_s": (w + wm) / 2}       # raw per-component weights, and shrunk toward the (layer,kind,head) mean
    for tag, (Rr, Dr) in ref.items():
        for suf, ww in variants.items():
            Dw = ww[..., None] * o["mse"].double()
            best = None
            for lam in torch.logspace(-6, 12, 600, dtype=torch.float64):
                gi = (R + lam * Dw + big).argmin(-1, keepdim=True)
                Dt, Rt = float(D.gather(-1, gi).sum()), float(R.gather(-1, gi).sum())   # judged with the raw D
                if Dt <= Dr and (best is None or Rt < best[0]):
                    best = (Rt, Dt, gi[..., 0].clone())
            Rt, Dt, gi = best
            steps = grid[gi].float()
            name = f"f{tag}{suf}"
            torch.save(steps, f"runs/steps2_{name}.pt")
            kv = [float(steps[:, k].log2().mean().exp2()) for k in (0, 1)]
            print(f"[{name}] same Fisher-D as per-layer {tag} ({Dt / Dr:.3f}x) with bits {Rt / Rr:.3f}x "
                  f"-> predicted payload gain x{Rr / Rt:.2f}; geo-mean step K {kv[0]:.2f} V {kv[1]:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
