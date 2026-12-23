"""Per-(layer, K/V) sensitivity to quantization noise + rate table, for step allocation (KVTC / KVTuner style).

For each dev sample (question fed AFTER the context, like the grader):
  * prefill context -> exact KV
  * teacher-force [feed + uncompressed reference answer] on top of the cache; baseline log-probs
  * for each layer l, kind in {k, v}, step s in STEPS: quantize ONLY that (l, kind) with the v5 transform at step s,
    measure KL(base || noisy) averaged over answer tokens, and delta NLL of the reference answer
  * all layers at uniform step 2 / 4 (additivity check)
  * rate: empirical entropy (bits/element) of round(z/s) per (layer, kind, step grid), summed over streams
Output: torch file with sums over samples (divide by counts)."""
import argparse
import json
import os
import time

import torch
from transformers import DynamicCache

from kvh import core

N_FIX = 3
GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0]
GRID_FINE = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dev.jsonl")
    ap.add_argument("--ref", default="")
    ap.add_argument("--sub", default="subs/v5")
    ap.add_argument("--steps", default="2,4,8")
    ap.add_argument("--every", type=int, default=2, help="use every k-th sample")
    ap.add_argument("--max_ans", type=int, default=160)
    ap.add_argument("--out", default="runs/obs_sens.pt")
    ap.add_argument("--keep", type=float, default=0.0, help=">0: measure under the KVzip eviction mask (needs v8+ sub)")
    ap.add_argument("--perhead", type=float, default=0.0, help=">0: also measure per-head KL at this step (head weights)")
    ap.add_argument("--fine_grid", action="store_true", help="finer step grid for the rate tables")
    a = ap.parse_args()
    global GRID
    if a.fine_grid:
        GRID = GRID_FINE
    if a.keep > 0:   # multi-token teacher forcing over a per-head masked cache needs causal masking among new tokens
        from transformers.modeling_utils import AttentionInterface
        from kvh.observe_fisher import kvh_attention_causal
        AttentionInterface.register("kvh", kvh_attention_causal)
    steps = [float(x) for x in a.steps.split(",")]

    model, tok = core.load_model()
    comp = core.load_submission(a.sub, model, tok)
    L = model.config.num_hidden_layers
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    samples = core.load_jsonl(a.data)
    refs = {}
    if a.ref and os.path.exists(os.path.join(a.ref, "preds.jsonl")):
        for l in open(os.path.join(a.ref, "preds.jsonl")):
            r = json.loads(l)
            refs[r["i"]] = r

    S = len(steps)
    kl = torch.zeros(L, 2, S, dtype=torch.float64)
    dnll = torch.zeros(L, 2, S, dtype=torch.float64)
    kl_all = torch.zeros(2, dtype=torch.float64)       # all layers uniform step 2 / 4
    bits = torch.zeros(L, 2, len(GRID), dtype=torch.float64)
    bits_h = torch.zeros(L, 2, 8, len(GRID), dtype=torch.float64)
    kl_h = torch.zeros(L, 2, 8, dtype=torch.float64)
    n_elem = 0.0
    n_samp = 0
    per_sample = []

    def quant(li, kind, k, v, step, T):
        pos = torch.arange(N_FIX, T, device="cuda")
        if kind == 0:
            X = comp._rope(k[0, :, N_FIX:].float(), pos, inverse=True)
            z = comp._to_z("k", li, X)
            Xr = comp._rope(comp._from_z("k", li, torch.round(z / step) * step), pos)
            out = k.clone()
        else:
            X = v[0, :, N_FIX:].float()
            z = comp._to_z("v", li, X)
            Xr = comp._from_z("v", li, torch.round(z / step) * step)
            out = v.clone()
        out[0, :, N_FIX:] = Xr.to(out.dtype)
        return out, z

    t0 = time.time()
    for idx, s in enumerate(samples):
        if idx % a.every:
            continue
        pre, feed = core.build_parts(tok, s)
        T = pre.shape[1]
        with torch.no_grad():
            kv, _, _ = core.prefill(model, comp, pre)
            if refs:
                ref = refs.get(idx)
                if ref is None or not ref["pred"].strip():
                    continue
                ans = tok(ref["pred"], add_special_tokens=False).input_ids[:a.max_ans] + [im_end]
            else:   # uncompressed greedy answer computed here (exact KV)
                ans = core.generate(model, tok, kv, T, feed, min(a.max_ans, int(s["max_new_tokens"])))[:a.max_ans] + [im_end]
                if len(ans) < 2:
                    continue
            seq = feed + ans
            inp = torch.tensor([seq], device="cuda")
            pos = torch.arange(T, T + len(seq), device="cuda")
            tgt = torch.tensor(ans, device="cuda")
            lo, hi = len(feed) - 1, len(seq) - 1
            cache = DynamicCache()
            for i, (k, v) in enumerate(kv):
                cache.update(k, v, i)
            keepm = None
            core.HEAD_MASKS.clear()
            if a.keep > 0:
                sc = comp._kvzip_scores(kv, pre)[:, :, N_FIX:].clone()
                sc[:, :, :1] = float("inf")
                flat = sc.flatten()
                kk = max(1, int(round(a.keep * flat.numel())))
                keepm = sc >= flat.kthvalue(flat.numel() - kk + 1).values              # [L,8,M]
                del sc, flat
                for i in range(L):
                    core.HEAD_MASKS[i] = torch.cat([torch.ones(1, 8, N_FIX, dtype=torch.bool, device="cuda"), keepm[i][None]], -1)

            def run():
                o = model(input_ids=inp, position_ids=pos[None], cache_position=pos, past_key_values=cache, use_cache=True)
                cache.crop(T)
                return o.logits[0, lo:hi].float().log_softmax(-1)

            base = run()
            p0 = base.exp()
            nll0 = -base.gather(-1, tgt[:, None]).mean()

            def measure():
                lp = run()
                return float((p0 * (base - lp)).sum(-1).mean()), float(-lp.gather(-1, tgt[:, None]).mean() - nll0)

            rec = {"i": idx, "task": s["task"], "T": T, "n_ans": len(ans), "kl": torch.zeros(L, 2, S)}
            for li in range(L):
                k, v = kv[li]
                for kind in (0, 1):
                    for si, st in enumerate(steps):
                        q, z = quant(li, kind, k, v, st, T)
                        lay = cache.layers[li]
                        orig = lay.keys if kind == 0 else lay.values
                        if kind == 0:
                            lay.keys = q
                        else:
                            lay.values = q
                        d_kl, d_nll = measure()
                        if kind == 0:
                            lay.keys = orig
                        else:
                            lay.values = orig
                        kl[li, kind, si] += d_kl
                        dnll[li, kind, si] += d_nll
                        rec["kl"][li, kind, si] = d_kl
                        del q
                    if a.perhead > 0:   # quantize ONE head of this (layer, kind) at a.perhead -> per-head KL weights
                        qh, _ = quant(li, kind, k, v, a.perhead, T)
                        lay = cache.layers[li]
                        orig = lay.keys if kind == 0 else lay.values
                        for h in range(8):
                            mixed = orig.clone()
                            mixed[:, h] = qh[:, h]
                            if kind == 0:
                                lay.keys = mixed
                            else:
                                lay.values = mixed
                            kl_h[li, kind, h] += measure()[0]
                            del mixed
                        if kind == 0:
                            lay.keys = orig
                        else:
                            lay.values = orig
                        del qh
                    # rate table from z (per stream = head x component row over tokens)
                    zr = z.permute(0, 2, 1).reshape(-1, z.shape[1])           # [1024, M]
                    M = zr.shape[1]
                    wt = (keepm[li].float().repeat_interleave(128, 0) if keepm is not None
                          else torch.ones_like(zr))                            # rates over kept tokens only
                    Mk = wt.sum(1, keepdim=True).clamp_min(1)
                    for gi, g in enumerate(GRID):
                        qq = torch.round(zr / g).clamp(-255, 255).long() + 255
                        cnt = torch.zeros(zr.shape[0], 511, device="cuda").scatter_add_(1, qq, wt)
                        pr = cnt / Mk
                        h = -(pr * torch.log2(pr.clamp_min(1e-12))).sum(1)    # bits per element per stream
                        bits[li, kind, gi] += float((h * Mk[:, 0]).sum())
                        bits_h[li, kind, :, gi] += (h * Mk[:, 0]).view(8, 128).sum(1).double().cpu()
                    del z, zr
            n_elem += 8 * 128 * (T - N_FIX) * (a.keep if a.keep > 0 else 1.0)   # per (layer, kind), kept tokens
            # additivity check: all layers, both kinds, uniform step
            for ui, st in enumerate((2.0, 4.0)):
                saved = [(cache.layers[li].keys, cache.layers[li].values) for li in range(L)]
                for li in range(L):
                    k, v = kv[li]
                    cache.layers[li].keys = quant(li, 0, k, v, st, T)[0]
                    cache.layers[li].values = quant(li, 1, k, v, st, T)[0]
                d_kl, _ = measure()
                kl_all[ui] += d_kl
                rec["kl_all_%g" % st] = d_kl
                for li in range(L):
                    cache.layers[li].keys, cache.layers[li].values = saved[li]
                del saved
            n_samp += 1
            per_sample.append(rec)
            print(f"[{idx}] {s['task']:18s} T={T:6d} ans={len(ans):3d} nll0={float(nll0):.3f} "
                  f"KLsum(step{steps[0]:g})={float(rec['kl'][:, :, 0].sum()):.4f} KLall2={rec['kl_all_2']:.4f} "
                  f"KLall4={rec['kl_all_4']:.4f} t={time.time() - t0:.0f}s", flush=True)
            core.HEAD_MASKS.clear()
            del kv, cache, base, p0
            torch.cuda.empty_cache()

    torch.save({"steps": steps, "grid": GRID, "n_samp": n_samp, "n_elem": n_elem,
                "head_step": a.perhead, "kl_head": kl_h / max(1, n_samp), "bits_head": bits_h / n_elem,
                "kl": kl / n_samp, "dnll": dnll / n_samp, "kl_all": kl_all / n_samp,
                "bits_per_elem": bits / n_elem, "per_sample": per_sample}, a.out)
    print("saved", a.out, "n_samp", n_samp)
    print("sum_l KL at steps", steps, ":", (kl / n_samp).sum((0, 1)).tolist(), " all-layers KL(2,4):", (kl_all / n_samp).tolist())


if __name__ == "__main__":
    main()
