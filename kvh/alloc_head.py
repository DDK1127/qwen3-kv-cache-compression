"""Per-(layer, K/V, head) step allocation. Layer distortion curve D_l(s) (KL interpolated over measured steps, as
in alloc.py) is split over heads by the per-head KL measured at one step: D_lh(s) = D_l(s) * w_lh. Rates are the
per-head empirical entropies. Also writes per-layer tables on the same (fine) grid for comparison.
  python -m kvh.alloc_head runs/obs_sens_h23.pt 8 _h23   ->  runs/steps_h_{tag}{sfx}.pt [L,2,8], runs/steps_{tag}{sfx}.pt [L,2]"""
import sys

import torch


def layer_D(o):
    steps = torch.tensor(o["steps"], dtype=torch.float64)
    grid = torch.tensor(o["grid"], dtype=torch.float64)
    kl = o["kl"].double().clamp_min(1e-9)
    ls, lk, lg = steps.log(), kl.log(), grid.log()
    D = torch.zeros(*kl.shape[:2], len(grid), dtype=torch.float64)
    for gi, g in enumerate(lg):
        if g <= ls[0]:
            D[:, :, gi] = (lk[:, :, 0] + 2.0 * (g - ls[0])).exp()
        elif g >= ls[-1]:
            sl = (lk[:, :, -1] - lk[:, :, -2]) / (ls[-1] - ls[-2])
            D[:, :, gi] = (lk[:, :, -1] + sl.clamp(0, 2) * (g - ls[-1])).exp()
        else:
            j = int(torch.searchsorted(ls, g.reshape(1)).item())
            w = (g - ls[j - 1]) / (ls[j] - ls[j - 1])
            D[:, :, gi] = (lk[:, :, j - 1] * (1 - w) + lk[:, :, j] * w).exp()
    return D, grid


def solve(D, R, grid, smax, target):
    best = None
    for lam in torch.logspace(-2, 9, 600, dtype=torch.float64):
        cost = R + lam * D + torch.where(grid > smax, float("inf"), 0.0)
        gi = cost.argmin(-1)
        Dt = float(D.gather(-1, gi[..., None]).sum())
        Rt = float(R.gather(-1, gi[..., None]).sum())
        if Dt <= target and (best is None or Rt < best[0]):
            best = (Rt, Dt, gi.clone())
    return best


def main(path, smax="8", suffix=""):
    o = torch.load(path)
    smax = float(smax)
    D, grid = layer_D(o)                                              # [L,2,G]
    R = o["bits_per_elem"].double()                                   # [L,2,G]
    klh = o["kl_head"].double().clamp_min(1e-12)                      # [L,2,8]
    w = klh / klh.sum(-1, keepdim=True)
    Dh = D[:, :, None, :] * w[..., None]                              # [L,2,8,G]
    Rh = o["bits_head"].double()                                      # [L,2,8,G]
    L = D.shape[0]
    g2 = int((grid - 2.0).abs().argmin())
    D2, R2 = float(D[:, :, g2].sum()), float(R[:, :, g2].sum())
    print(f"uniform 2: predicted KL {D2:.4f}, rate {R2 / (2 * L):.3f} bits/elem; head-weight spread (max/min within layer): "
          f"median {float((w.amax(-1) / w.amin(-1).clamp_min(1e-9)).median()):.1f}")
    for tag, f in (("safe", 0.6), ("s7", 0.7), ("mid", 0.8), ("eq", 1.0)):
        Rt, Dt, gi = solve(D, R, grid, smax, D2 * f)
        torch.save(grid[gi].float(), f"runs/steps_{tag}{suffix}.pt")
        Rth, Dth, gih = solve(Dh, Rh, grid, smax, D2 * f)
        torch.save(grid[gih].float(), f"runs/steps_h_{tag}{suffix}.pt")
        print(f"[{tag}] target {f:.1f}x: per-layer rate {Rt / (2 * L):.3f} | per-head rate {Rth / (2 * L):.3f} bits/elem "
              f"-> per-head saves {100 * (1 - Rth / Rt):.1f}% (pred KL {Dt:.4f} / {Dth:.4f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
