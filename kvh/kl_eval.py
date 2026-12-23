"""End-to-end continuous "performance guard": KL of the answer distribution, compressed vs uncompressed.

For each sample (default: CALIB set, disjoint from dev/holdout): uncompressed greedy answer (cached on disk);
for each config: compress -> torch.save -> decompress (the real submission code path), then teacher-force
[feed + reference answer] on the restored cache and measure, over answer tokens:
  KL(p_exact || p_comp)  (mean), top-1 agreement with the reference token, delta NLL.
Lower noise than 0/1 task scores, no generation. Usage like sweep:
  python -m kvh.kl_eval --sub subs/v9 --name NAME --cfg "tag:ENV=.." ...
"""
import argparse
import importlib.util
import io
import json
import os
import time

import torch
from transformers import DynamicCache

from kvh import core
from kvh.sweep import load_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--max_ans", type=int, default=160)
    ap.add_argument("--maxtok", type=int, default=0)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    cfgs = []   # "tag:ENV=.."  or  "tag@subs/other:ENV=.."  (per-config submission dir)
    for c in a.cfg:
        tag, _, rest = c.partition(":")
        tag, _, sub = tag.partition("@")
        cfgs.append((tag, dict(kv.split("=", 1) for kv in rest.split()), sub or a.sub))
    model, tok = core.load_model()
    comps = []
    for tag, env, sub in cfgs:
        mod = load_mod(sub, env)
        core.seed_all(0)
        comps.append((tag, mod.KVCompressor(model, tok)))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    samples = [x for x in core.load_jsonl(a.data) if not a.maxtok or x["n_tokens"] <= a.maxtok][:a.n or None]
    acache_path = f"runs/ans_cache_{os.path.basename(a.data).split('.')[0]}_{a.maxtok}_{a.max_ans}.json"
    acache = json.load(open(acache_path)) if os.path.exists(acache_path) else {}
    res = {tag: {"kl": [], "agree": [], "dnll": [], "ratio_o": 0, "ratio_c": 0, "task": [], "margins": [], "minm": []} for tag, _, _ in cfgs}
    base_margins = []

    def margins(lp, tgt):
        """log-prob margin of the reference token over the best other token, per answer position (<0 = greedy flip)."""
        ar = torch.arange(len(tgt), device=lp.device)
        ref = lp[ar, tgt]
        oth = lp.clone()
        oth[ar, tgt] = -float("inf")
        return (ref - oth.max(-1).values).tolist()
    t0 = time.time()
    for i, s in enumerate(samples):
        pre, feed = core.build_parts(tok, s)
        T = pre.shape[1]
        with torch.no_grad():
            kv, queries, _ = core.prefill(model, comps[0][1], pre)   # v8/v9 have no observe_prefill -> shared
            if str(i) not in acache:
                acache[str(i)] = core.generate(model, tok, kv, T, feed, min(a.max_ans, int(s["max_new_tokens"])))[:a.max_ans]
            ans = acache[str(i)] + [im_end]
            seq = feed + ans
            tgt = torch.tensor(ans, device="cuda")
            lo = len(feed) - 1

            def run(restored):
                """token-by-token, exactly like core.generate (feed then teacher-forced answer)."""
                core.HEAD_MASKS.clear()
                cache = DynamicCache()
                for li, item in enumerate(restored):
                    cache.update(item[0].to("cuda", torch.bfloat16).contiguous(),
                                 item[1].to("cuda", torch.bfloat16).contiguous(), li)
                    if len(item) == 3 and item[2] is not None:
                        core.HEAD_MASKS[li] = item[2].to("cuda", torch.bool)
                lp = []
                try:
                    for j in range(len(seq) - 1):
                        pos = torch.tensor([T + j], device="cuda")
                        o = model(input_ids=torch.tensor([[seq[j]]], device="cuda"), position_ids=pos[None],
                                  cache_position=pos, past_key_values=cache, use_cache=True)
                        if j >= lo:
                            lp.append(o.logits[0, -1].float().log_softmax(-1))
                finally:
                    core.HEAD_MASKS.clear()
                return torch.stack(lp)

            base_lp = run([(k, v) for k, v in kv])
            base_margins.extend(margins(base_lp, tgt))
            p0 = base_lp.exp()
            nll0 = -base_lp.gather(-1, tgt[:, None]).mean()
            shared_cache = {}
            for tag, comp in comps:
                info = {"input_ids": pre, "context_length": T, "query_window": queries[0].shape[2], "_cache": shared_cache}
                obj = comp.compress(kv, queries, info)
                core.check_hooks(model)
                blob = core.serialize(obj)
                orig = sum(k.numel() * k.element_size() * 2 for k, _ in kv)
                del obj
                restored = comp.decompress(torch.load(io.BytesIO(blob), weights_only=False))
                lp = run(restored)
                r = res[tag]
                r["kl"].append(float((p0 * (base_lp - lp)).sum(-1).mean()))
                r["agree"].append(float((lp.argmax(-1) == tgt).float().mean()))
                r["dnll"].append(float(-lp.gather(-1, tgt[:, None]).mean() - nll0))
                r["ratio_o"] += orig
                r["ratio_c"] += len(blob)
                r["task"].append(s["task"])
                mg = margins(lp, tgt)
                r["margins"].extend(mg)
                r["minm"].append(min(mg))
                del restored, lp
            del kv, queries, base_lp, p0
            torch.cuda.empty_cache()
        print(f"[{i}] {s['task']:18s} T={T:6d} ans={len(ans):3d} " + " ".join(f"{t}:kl={res[t]['kl'][-1]:.4f}" for t, _, _ in cfgs)
              + f" t={time.time() - t0:.0f}s", flush=True)
    json.dump(acache, open(acache_path, "w"))
    os.makedirs("runs/kl", exist_ok=True)
    summ = {}
    for tag, env, sub in cfgs:
        r = res[tag]
        kl = torch.tensor(r["kl"])
        summ[tag] = {"env": env, "sub": sub, "ratio": r["ratio_o"] / r["ratio_c"], "kl_mean": float(kl.mean()),
                     "kl_p90": float(kl.quantile(0.9)), "agree": float(torch.tensor(r["agree"]).mean()),
                     "dnll": float(torch.tensor(r["dnll"]).mean()), "per_item_kl": r["kl"], "task": r["task"],
                     "flip_items": sum(m < 0 for m in r["minm"]) / max(1, len(r["minm"])),
                     "m_p10": float(torch.tensor(r["margins"]).quantile(0.1)), "per_item_minm": r["minm"]}
        print(f"== {a.name}/{tag} ratio={summ[tag]['ratio']:.1f} KL={summ[tag]['kl_mean']:.4f} "
              f"KLp90={summ[tag]['kl_p90']:.4f} top1-agree={summ[tag]['agree']:.4f} dNLL={summ[tag]['dnll']:.4f} "
              f"flip-items={summ[tag]['flip_items']:.3f} margin-p10={summ[tag]['m_p10']:.3f} "
              f"(base p10 {float(torch.tensor(base_margins).quantile(0.1)):.3f})")
    json.dump(summ, open(f"runs/kl/{a.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
