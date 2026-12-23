"""Per-component Fisher sensitivity of the answer w.r.t. the (evicted) KV cache, in the transform (PCA) domain.

For each CALIB sample (question fed after the context, like the grader):
  * prefill context; uncompressed greedy answer (exact KV) = target
  * KVzip keep mask at --keep (v8 scoring, global ranking) -> per-head attention masks (eviction regime)
  * forward [feed + answer] on the masked cache with the cache as leaf tensors; backward NLL(answer)
  * g_K (post-RoPE) -> inverse-RoPE -> dL/dz_k = Ti_k^T g ; g_V -> dL/dz_v = Ti_v^T g
  * accumulate per (layer, kind, head, component): sum over kept tokens of (dL/dz)^2, token counts
  * rate/distortion tables per component over a step grid from z of kept tokens:
      bits(step) = empirical entropy * count, mse(step) = sum (round(z/s) s - z)^2
Output: runs/obs_fisher.pt"""
import argparse
import os
import time

import torch
from transformers import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import AttentionInterface

from kvh import core

N_FIX = 3
GRID = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0]


def kvh_attention_causal(module, query, key, value, attention_mask, **kw):
    """Per-head cache mask + causal mask among the new tokens (multi-token forward)."""
    m = core.HEAD_MASKS.get(module.layer_idx)
    if m is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
    q_len = query.shape[2]
    extra = key.shape[2] - m.shape[-1]
    g = module.num_key_value_groups
    cache_part = m.repeat_interleave(g, dim=1)[:, :, None, :].expand(-1, -1, q_len, -1)
    causal = torch.ones(q_len, extra, dtype=torch.bool, device=m.device).tril(diagonal=extra - q_len)
    full = torch.cat([cache_part, causal[None, None].expand(1, cache_part.shape[1], -1, -1)], -1)
    kw.pop("is_causal", None)
    return sdpa_attention_forward(module, query, key, value, full, is_causal=False, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--max_ans", type=int, default=160)
    ap.add_argument("--out", default="runs/obs_fisher.pt")
    ap.add_argument("--maxtok", type=int, default=0)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    os.environ["KVC_KEEP"] = str(a.keep)
    AttentionInterface.register("kvh", kvh_attention_causal)
    model, tok = core.load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    comp = core.load_submission("subs/v8", model, tok)
    L = model.config.num_hidden_layers
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    G = len(GRID)
    fish = torch.zeros(L, 2, 8, 128, dtype=torch.float64, device="cuda")
    cnt_tok = torch.zeros(L, 8, dtype=torch.float64, device="cuda")
    bits = torch.zeros(L, 2, 8, 128, G, dtype=torch.float64, device="cuda")
    mse = torch.zeros(L, 2, 8, 128, G, dtype=torch.float64, device="cuda")
    grid = torch.tensor(GRID, device="cuda")
    t0 = time.time()
    n_s = 0
    data = [x for x in core.load_jsonl(a.data) if not a.maxtok or x["n_tokens"] <= a.maxtok]
    for idx, s in enumerate(data[:a.n or None]):
        try:
            pre, feed = core.build_parts(tok, s)
            T = pre.shape[1]
            M = T - N_FIX
            with torch.no_grad():
                kv, _, _ = core.prefill(model, comp, pre)
                ans = core.generate(model, tok, kv, T, feed, min(a.max_ans, int(s["max_new_tokens"])))[:a.max_ans] + [im_end]
                score = comp._kvzip_scores(kv, pre)
                sc = score[:, :, N_FIX:].clone()
                sc[:, :, :1] = float("inf")
                flat = sc.flatten()
                k = max(1, int(round(a.keep * flat.numel())))
                keep = sc >= flat.kthvalue(flat.numel() - k + 1).values                    # [L,8,M]
                del score, sc, flat
            core.HEAD_MASKS.clear()
            leaves = []
            cache = DynamicCache()
            for li, (kk, vv) in enumerate(kv):
                Kl = kk.detach().clone().requires_grad_(True)
                Vl = vv.detach().clone().requires_grad_(True)
                leaves.append((Kl, Vl))
                cache.update(Kl, Vl, li)
                core.HEAD_MASKS[li] = torch.cat([torch.ones(1, 8, N_FIX, dtype=torch.bool, device="cuda"), keep[li][None]], -1)
            seq = feed + ans
            inp = torch.tensor([seq], device="cuda")
            pos = torch.arange(T, T + len(seq), device="cuda")
            lo, hi = len(feed) - 1, len(seq) - 1
            out = model(input_ids=inp, position_ids=pos[None], cache_position=pos, past_key_values=cache, use_cache=True)
            lp = out.logits[0, lo:hi].float().log_softmax(-1)
            nll = -lp.gather(-1, torch.tensor(ans, device="cuda")[:, None]).sum()
            nll.backward()
            core.HEAD_MASKS.clear()
            with torch.no_grad():
                p = torch.arange(N_FIX, T, device="cuda")
                for li in range(L):
                    Kl, Vl = leaves[li]
                    km = keep[li].float()                                                      # [8,M]
                    cnt_tok[li] += km.sum(-1).double()
                    for kind in (0, 1):
                        if kind == 0:
                            g = comp._rope(Kl.grad[0, :, N_FIX:].float(), p, inverse=True)      # adjoint of rotation
                            Ti = comp.Ti["k"][li]
                            X = comp._rope(kv[li][0][0, :, N_FIX:].float(), p, inverse=True)
                            z = comp._to_z("k", li, X)
                        else:
                            g = Vl.grad[0, :, N_FIX:].float()
                            Ti = comp.Ti["v"][li]
                            z = comp._to_z("v", li, kv[li][1][0, :, N_FIX:].float())
                        gz = torch.einsum("hed,hne->hnd", Ti, g)                                # dL/dz = Ti^T g  [8,M,128]
                        fish[li, kind] += ((gz ** 2) * km[:, :, None]).sum(1).double()
                        # rate / distortion tables over kept tokens
                        for gi, st in enumerate(GRID):
                            q = torch.round(z / st)
                            err = ((q * st - z) ** 2 * km[:, :, None]).sum(1)                   # [8,128]
                            mse[li, kind, :, :, gi] += err.double()
                            qq = (q.clamp(-255, 255) + 255).long().permute(0, 2, 1)             # [8,128,M]
                            w = km[:, None, :].expand_as(qq)
                            h = torch.zeros(8, 128, 511, device="cuda").scatter_add_(2, qq, w)
                            n = h.sum(-1, keepdim=True).clamp_min(1)
                            pr = h / n
                            bits[li, kind, :, :, gi] += (-(pr * torch.log2(pr.clamp_min(1e-12))).sum(-1) * n[..., 0]).double()
                        del gz, g, z
            n_s += 1
            print(f"[{idx}] {s['task']:18s} T={T:6d} ans={len(ans):3d} nll={float(nll):.3f} t={time.time() - t0:.0f}s", flush=True)
            del kv, leaves, cache, out, lp, nll, keep
            torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            print(f"[{idx}] {s['task']} T={pre.shape[1]} OOM -> skipped", flush=True)
            core.HEAD_MASKS.clear()
            for n_ in ("kv", "leaves", "cache", "out", "lp", "nll", "keep", "score"):
                locals().pop(n_, None)
            kv = leaves = cache = out = lp = nll = keep = None
            torch.cuda.empty_cache()
    torch.save({"grid": GRID, "keep": a.keep, "n_samp": n_s, "fisher": fish.cpu(), "cnt_tok": cnt_tok.cpu(),
                "bits": bits.cpu(), "mse": mse.cpu()}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
