"""Prototype of Attention Matching (Zweiger et al., arXiv 2602.16284) on top of KVzip selection, without quantization.

Per (layer, KV head): reference queries = KVzip "repeat the context" queries (captured with a research-only hook, sub-
sampled to R rows over the 4 query heads). Kept keys S = KVzip global top-k (+ chat prefix). Variants:
  ev   : plain eviction (kept K/V unchanged)
  ls   : refit kept values by ridge least squares so the context-block attention output on the reference queries
         matches the full cache: C = V_S + X^T (X X^T + lam I)^-1 (Y - X V_S)   (dual form, R x R solve)
  w    : integer multiplicity per kept key (w >= 1, emulated by duplicate keys, legal per TA) fit so the block's attention
         mass sum_j exp(q k_j) is matched (projected gradient on the mass ratio), original values
  wls  : multiplicities, then value refit with the reweighted attention
Measures answer-token KL / margins under teacher forcing with the uncompressed model's own answer (like kl_eval).
  python -m kvh.am_kl --data data/calib.jsonl --cfg ev20 --cfg ls15 ...   (cfg = variant + keep percent [+ 'e3' lam])
"""
import argparse
import json
import math
import os
import re
import time

import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from kvh import core
from kvh.sweep import load_mod

R = 4096


def capture_queries(model, comp, kv, ids, T, gen, N_FIX, CHUNK):
    """KVzip repeat prefill (same prompts/chunks as v14) -> per layer [8, R, 128] post-RoPE queries (4 q heads pooled)."""
    cache = DynamicCache()
    for li, (k, v) in enumerate(kv):
        cache.update(k, v, li)
    L = len(kv)
    bank = [[] for _ in range(L)]
    n_tot = 4 * T
    p = min(1.0, 1.3 * R / max(1, n_tot))
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def hk(mod, args, kw, li=li):
            hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
            cos, sin = kw["position_embeddings"]
            shp = (*hs.shape[:-1], -1, 128)
            q = mod.q_norm(mod.q_proj(hs).view(shp)).transpose(1, 2)
            q, _ = apply_rotary_pos_emb(q, q, cos, sin)
            n = q.shape[2]
            qg = q[0].reshape(8, 4 * n, 128)
            sel = torch.rand(4 * n, generator=gen, device="cuda") < p
            bank[li].append(qg[:, sel].float())
        hooks.append(layer.self_attn.register_forward_pre_hook(hk, with_kwargs=True))
    try:
        for s in range(N_FIX, T, CHUNK):
            e = min(T, s + CHUNK)
            prompt = comp.rep_first if s == N_FIX else comp.rep_next + ids[s - 8:s]
            new = prompt + comp.suffix_ids + ids[s:e]
            pos = torch.arange(T, T + len(new), device="cuda")
            model(input_ids=torch.tensor([new], device="cuda"), position_ids=pos[None], cache_position=pos,
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache.crop(T)
    finally:
        for h in hooks:
            h.remove()
    out = []
    for li in range(L):
        Q = torch.cat(bank[li], 1)
        if Q.shape[1] > R:
            Q = Q[:, torch.randperm(Q.shape[1], generator=gen, device="cuda")[:R]]
        out.append(Q)
    return out


def fit_w(A, iters=300):
    """min ||A w - 1||^2 s.t. w >= 1 (A = block attention weights / full mass, [R, t]) -> integer multiplicities."""
    w = torch.ones(A.shape[1], device=A.device)
    v = torch.randn(A.shape[1], device=A.device)
    for _ in range(20):
        v = A.T @ (A @ v)
        v = v / v.norm()
    lip = float((A @ v).norm() ** 2) + 1e-12
    for _ in range(iters):
        w = (w - (A.T @ (A @ w - 1.0)) / lip).clamp_min(1.0)
    return w.round().clamp(1, 64)


def compact_head(Q, K, V, S, variant, lam_e):
    """Q [R,128], K/V [T,128] float (post-RoPE K), S index tensor of kept positions -> (K_S, V_S', w int)."""
    lg = Q @ K.T / math.sqrt(128)
    mx = lg.max(1, keepdim=True).values
    E = (lg - mx).exp()                                    # [R, T]
    mass = E.sum(1)
    Es = E[:, S]
    Ks, Vs = K[S], V[S]
    w = torch.ones(len(S), device=Q.device)
    if variant in ("w", "wls"):
        w = fit_w(Es / mass[:, None])
    if variant in ("ls", "wls"):
        Y = (E @ V) / mass[:, None]                        # full-block output [R,128]
        Xw = Es * w[None, :]
        X = Xw / Xw.sum(1, keepdim=True)
        lam = lam_e * float((X * X).sum()) / X.shape[1] + 1e-12
        Rr = Y - X @ Vs
        if X.shape[1] <= X.shape[0]:
            G = X.T @ X
            G.diagonal().add_(lam)
            Vs = Vs + torch.linalg.solve(G, X.T @ Rr)
        else:
            G = X @ X.T
            G.diagonal().add_(lam)
            Vs = Vs + X.T @ torch.linalg.solve(G, Rr)
    return Ks, Vs, w


def build(kv, Qs, keep, N_FIX, variant, lam_e):
    """-> restored list of (k [1,8,Lmax,128], v, mask [1,8,Lmax]) with multiplicities as duplicate keys."""
    out = []
    for li, (k, v) in enumerate(kv):
        heads = []
        for h in range(8):
            S = torch.cat([torch.arange(N_FIX, device="cuda"), keep[li, h].nonzero()[:, 0] + N_FIX])
            Ks, Vs, w = compact_head(Qs[li][h], k[0, h].float(), v[0, h].float(), S, variant, lam_e)
            rep = w.long()
            heads.append((Ks.repeat_interleave(rep, 0), Vs.repeat_interleave(rep, 0)))
        Lm = max(x[0].shape[0] for x in heads)
        K = torch.zeros(1, 8, Lm, 128, device="cuda")
        Vv = torch.zeros(1, 8, Lm, 128, device="cuda")
        m = torch.zeros(1, 8, Lm, dtype=torch.bool, device="cuda")
        for h, (a, b) in enumerate(heads):
            K[0, h, :a.shape[0]] = a
            Vv[0, h, :b.shape[0]] = b
            m[0, h, :a.shape[0]] = True
        out.append((K.to(torch.bfloat16), Vv.to(torch.bfloat16), m))
    return out


def tf_logprobs(model, restored, T, seq, lo):
    core.HEAD_MASKS.clear()
    cache = DynamicCache()
    for li, item in enumerate(restored):
        cache.update(item[0].contiguous(), item[1].contiguous(), li)
        if len(item) == 3:
            core.HEAD_MASKS[li] = item[2]
    lp = []
    try:
        for j in range(len(seq) - 1):
            pos = torch.tensor([T + j], device="cuda")
            o = model(input_ids=torch.tensor([[seq[j]]], device="cuda"), position_ids=pos[None], cache_position=pos,
                      past_key_values=cache, use_cache=True)
            if j >= lo:
                lp.append(o.logits[0, -1].float().log_softmax(-1))
    finally:
        core.HEAD_MASKS.clear()
    return torch.stack(lp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="subs/v14")
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max_ans", type=int, default=64)
    ap.add_argument("--name", default="AM")
    a = ap.parse_args()
    cfgs = []
    for c in a.cfg:
        m = re.fullmatch(r"(ev|ls|w|wls)(\d+)(e\d)?", c)
        cfgs.append((c, m.group(1), int(m.group(2)) / 100, 10.0 ** -int(m.group(3)[1:]) if m.group(3) else 1e-2))
    model, tok = core.load_model()
    mod = load_mod(a.sub, {"KVC_KEEP": "0.20"})
    comp = mod.KVCompressor(model, tok)
    N_FIX, CHUNK, N_SINK = mod.N_FIX, mod.CHUNK, mod.N_SINK
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    samples = core.load_jsonl(a.data)[:a.n or None]
    acp = f"runs/ans_cache_am_{os.path.basename(a.data).split('.')[0]}_{a.max_ans}.json"
    acache = json.load(open(acp)) if os.path.exists(acp) else {}
    res = {c[0]: {"kl": [], "minm": [], "m": [], "slots": 0.0, "kept": 0.0} for c in cfgs}
    gen = torch.Generator(device="cuda").manual_seed(0)
    t0 = time.time()
    for i, s in enumerate(samples):
        pre, feed = core.build_parts(tok, s)
        T = pre.shape[1]
        ids = pre[0].tolist()
        with torch.no_grad():
            kv, _, _ = core.prefill(model, comp, pre)
            if str(i) not in acache:
                acache[str(i)] = core.generate(model, tok, kv, T, feed, min(a.max_ans, int(s["max_new_tokens"])))[:a.max_ans]
            ans = acache[str(i)] + [im_end]
            seq, lo = feed + ans, len(feed) - 1
            tgt = torch.tensor(ans, device="cuda")
            base = tf_logprobs(model, [(k, v) for k, v in kv], T, seq, lo)
            score = comp._kvzip_scores(kv, pre[:, :T])
            sc = score[:, :, N_FIX:].clone()
            sc[:, :, :max(0, N_SINK - N_FIX)] = float("inf")
            flat = sc.flatten()
            Qs = capture_queries(model, comp, kv, ids, T, gen, N_FIX, CHUNK)
            line = []
            for tag, var, frac, lam_e in cfgs:
                kk = max(1, int(round(frac * flat.numel())))
                keep = sc >= flat.kthvalue(flat.numel() - kk + 1).values
                restored = build(kv, Qs, keep, N_FIX, var, lam_e)
                lp = tf_logprobs(model, restored, T, seq, lo)
                r = res[tag]
                r["kl"].append(float((base.exp() * (base - lp)).sum(-1).mean()))
                ar = torch.arange(len(tgt), device="cuda")
                oth = lp.clone()
                oth[ar, tgt] = -float("inf")
                mg = (lp[ar, tgt] - oth.max(-1).values).tolist()
                r["m"].extend(mg)
                r["minm"].append(min(mg))
                r["slots"] += sum(float(x[2].sum()) for x in restored) / (len(kv) * 8 * T)
                r["kept"] += float(keep.float().mean())
                line.append(f"{tag}:{r['kl'][-1]:.4f}")
                del restored, lp
            del kv, Qs, score, sc, flat, base
            torch.cuda.empty_cache()
        print(f"[{i}] {s['task']:16s} T={T:6d} " + " ".join(line) + f" t={time.time() - t0:.0f}s", flush=True)
    json.dump(acache, open(acp, "w"))
    n = len(samples)
    for tag, *_ in cfgs:
        r = res[tag]
        kl = torch.tensor(r["kl"])
        print(f"== {a.name}/{tag} kept={r['kept'] / n:.3f} slots/T={r['slots'] / n:.3f} KL={float(kl.mean()):.4f} "
              f"KLp90={float(kl.quantile(0.9)):.4f} flip-items={sum(m < 0 for m in r['minm']) / n:.2f} "
              f"margin-p10={float(torch.tensor(r['m']).quantile(0.1)):.3f}")


if __name__ == "__main__":
    main()
