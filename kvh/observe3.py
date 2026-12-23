"""Observation 3: is a FIXED (calibration) PCA basis good for pre-RoPE keys / post-RoPE keys / values?
Calibration: first NC samples; test: next NT samples (different tasks/lengths).
Reports per rank r: mean relative residual energy ||x - P_r x||^2 / ||x||^2 on test tokens, per layer group.
usage: python -m kvh.observe3 NC NT
"""
import sys, torch
from transformers import DynamicCache
from kvh import core

NC = int(sys.argv[1]) if len(sys.argv) > 1 else 8
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 8
RANKS = (8, 16, 32, 48, 64)
samples = core.load_jsonl("data/dev.jsonl")
model, tok = core.load_model()
L, H, D = 36, 8, 128
kinds = ("k_pre", "k_post", "v")


@torch.no_grad()
def grab(s):
    ids = core.build_ids(tok, s)[:, :-1]
    pre = [None] * L
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def hk(mod, args, kw, li=li):
            hs = kw["hidden_states"]
            pre[li] = mod.k_norm(mod.k_proj(hs).view(*hs.shape[:-1], -1, D)).transpose(1, 2)[0].float()  # [8,T,128]
        hooks.append(layer.self_attn.register_forward_pre_hook(hk, with_kwargs=True))
    try:
        out = model(input_ids=ids, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    post = [l.keys[0].float() for l in out.past_key_values.layers]
    vals = [l.values[0].float() for l in out.past_key_values.layers]
    return {"k_pre": pre, "k_post": post, "v": vals}


cov = {k: torch.zeros(L, H, D, D, device="cuda") for k in kinds}
mean = {k: torch.zeros(L, H, D, device="cuda") for k in kinds}
cnt = 0
for s in samples[:NC]:
    g = grab(s)
    for k in kinds:
        for li in range(L):
            x = g[k][li]
            cov[k][li] += torch.einsum("htd,hte->hde", x, x)
            mean[k][li] += x.sum(1)
    cnt += g["v"][0].shape[1]
    del g; torch.cuda.empty_cache()
    print("calib", s["task"], flush=True)

basis = {}
for k in kinds:
    mu = mean[k] / cnt
    c = cov[k] / cnt - torch.einsum("lhd,lhe->lhde", mu, mu)
    evals, evecs = torch.linalg.eigh(c)              # ascending
    basis[k] = (mu, evecs.flip(-1))                  # columns = principal directions, descending
torch.save({k: (basis[k][0].cpu(), basis[k][1].cpu()) for k in kinds}, "runs/pca_basis_obs.pt")

res = {k: torch.zeros(len(RANKS), L) for k in kinds}
nt = 0
for s in samples[NC:NC + NT]:
    g = grab(s)
    for k in kinds:
        mu, U = basis[k]
        for li in range(L):
            x = g[k][li] - mu[li][:, None]           # [8,T,128] centred
            tot = (x ** 2).sum()
            z = torch.einsum("htd,hdr->htr", x, U[li])  # coordinates in PCA basis
            e = (z ** 2).sum(1)                       # [8,128] energy per component
            for j, r in enumerate(RANKS):
                res[k][j, li] += (1 - e[:, :r].sum() / tot).item()
    nt += 1
    del g; torch.cuda.empty_cache()
    print("test", s["task"], flush=True)

for k in kinds:
    r = res[k] / nt
    print(f"\n{k}: residual energy fraction (fixed calib basis, centred) — rows rank, cols layers 0..35 (every 5th) and mean")
    for j, rk in enumerate(RANKS):
        print(f"  r={rk:3d} mean={r[j].mean():.3f} | " + " ".join(f"{x:.2f}" for x in r[j, ::5].tolist()))
