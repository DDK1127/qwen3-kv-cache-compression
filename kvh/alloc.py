"""Per-(layer, K/V) step allocation from observe_sens output (Lagrangian rate-distortion, KVTC-style).
Distortion D(l,kind,s) = mean KL interpolated in log-log over measured steps; rate = empirical entropy table.
Writes runs/steps_<tag>.pt ([L,2] float) for several distortion budgets relative to uniform step 2."""
import sys

import torch


def main(path="runs/obs_sens.pt", smax="8", suffix=""):
    o = torch.load(path)
    smax = float(smax)
    steps = torch.tensor(o["steps"], dtype=torch.float64)            # measured steps, e.g. 2,4,8
    grid = torch.tensor(o["grid"], dtype=torch.float64)
    kl = o["kl"].double().clamp_min(1e-9)                             # [L,2,S]
    rate = o["bits_per_elem"].double()                                # [L,2,G]
    L = kl.shape[0]
    ls, lk = steps.log(), kl.log()
    lg = grid.log()
    D = torch.zeros(L, 2, len(grid), dtype=torch.float64)
    for gi, g in enumerate(lg):
        if g <= ls[0]:
            D[:, :, gi] = (lk[:, :, 0] + 2.0 * (g - ls[0])).exp()                 # quadratic below first point
        elif g >= ls[-1]:
            sl = (lk[:, :, -1] - lk[:, :, -2]) / (ls[-1] - ls[-2])
            D[:, :, gi] = (lk[:, :, -1] + sl.clamp(0, 2) * (g - ls[-1])).exp()
        else:
            j = int(torch.searchsorted(ls, g.reshape(1)).item())
            w = (g - ls[j - 1]) / (ls[j] - ls[j - 1])
            D[:, :, gi] = (lk[:, :, j - 1] * (1 - w) + lk[:, :, j] * w).exp()
    g2 = int((grid - 2.0).abs().argmin())
    D2, R2 = float(D[:, :, g2].sum()), float(rate[:, :, g2].sum())
    print(f"uniform step 2: predicted sum-KL {D2:.4f}, measured all-layer KL {o['kl_all'][0]:.4f} | "
          f"rate {R2 / (2 * L):.3f} bits/elem")
    print(f"uniform step 4: predicted sum-KL {float(D[:, :, int((grid - 4).abs().argmin())].sum()):.4f}, "
          f"measured all-layer KL {o['kl_all'][1]:.4f}")
    print("most sensitive (l,kind) at step 2:", [(int(i) // 2, "kv"[int(i) % 2], round(float(D[:, :, g2].flatten()[i]), 5))
                                                  for i in D[:, :, g2].flatten().argsort(descending=True)[:8]])
    for tag, f in (("safe", 0.6), ("s7", 0.7), ("mid", 0.8), ("eq", 1.0), ("agg", 1.4)):
        target = D2 * f
        best = None
        for lam in torch.logspace(-2, 8, 400, dtype=torch.float64):
            cost = rate + lam * D + torch.where(grid > smax, float("inf"), 0.0)
            gi = cost.argmin(-1)                                                 # [L,2]
            Dt = float(D.gather(-1, gi[..., None]).sum())
            Rt = float(rate.gather(-1, gi[..., None]).sum())
            if Dt <= target and (best is None or Rt < best[0]):
                best = (Rt, Dt, gi.clone())
        Rt, Dt, gi = best
        st = grid[gi].float()
        torch.save(st, f"runs/steps_{tag}{suffix}.pt")
        print(f"[{tag}] target {f:.1f}x uniform-2 KL: rate {Rt / (2 * L):.3f} bits/elem "
              f"({R2 / Rt:.3f}x smaller than uniform 2), predicted KL {Dt:.4f}")
        print("   K steps:", [f"{x:g}" for x in st[:, 0].tolist()])
        print("   V steps:", [f"{x:g}" for x in st[:, 1].tolist()])


if __name__ == "__main__":
    main(*sys.argv[1:])
