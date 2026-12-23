"""Build hybrid per-layer step tables ([L, 2] = (K step, V step) per layer, same format as alloc.py).  python -m kvh.mix_steps"""
import torch

safe, mid = torch.load("runs/steps_safe.pt"), torch.load("runs/steps_mid.pt")
assert safe.shape == mid.shape and safe.shape[1] == 2, safe.shape
out = {
    "ksvm": torch.stack([safe[:, 0], mid[:, 1]], 1),      # keys safe, values mid
    "kmvs": torch.stack([mid[:, 0], safe[:, 1]], 1),      # keys mid, values safe
    "midcap": torch.minimum(mid, 2 * safe),               # mid, but never coarser than 2x safe
}
g = lambda x: float(x.log().mean().exp())
for k, v in out.items():
    torch.save(v.to(safe.dtype).clone(), f"runs/steps_{k}.pt")
    print(f"{k:7s} K geo {g(v[:, 0]):.2f}  V geo {g(v[:, 1]):.2f}")
print(f"safe    K geo {g(safe[:, 0]):.2f}  V geo {g(safe[:, 1]):.2f}\nmid     K geo {g(mid[:, 0]):.2f}  V geo {g(mid[:, 1]):.2f}")
