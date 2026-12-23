"""Fast single-process sweep: prefill once per sample, then evaluate several compressor configs.
Each config = dict of env overrides applied to the submission module's globals (module re-read per config).
Still serializes with torch.save + torch.load (size measured exactly like run_eval), but in one process.
usage: python -m kvh.sweep --sub subs/v2 --data data/quick.jsonl --ref runs/ref_quick --name NAME \
          --cfg "A:KVC_BUDGET=64" --cfg "B:KVC_BUDGET=32 KVC_SHARED=1"
"""
import argparse, io, json, os, time, importlib.util
import torch
from kvh import core


def load_mod(sub, env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location(f"compress_{abs(hash(tuple(env.items())))}",
                                                      os.path.join(sub, "compress.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--data", default="data/quick.jsonl")
    ap.add_argument("--ref", default="runs/ref_quick")
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--tasks", default="", help="comma list: only run samples of these tasks")
    ap.add_argument("--skip_tasks", default="", help="comma list: skip samples of these tasks")
    ap.add_argument("--start", type=int, default=0, help="resume: skip sample indices below this")
    ap.add_argument("--perturb", type=float, default=0.0, help="robustness: relative N(0,1) noise on the prefill KV "
                    "(before compress) and on the restored KV (before decoding); ~2^-8 = one bf16 ulp, mimics another GPU")
    ap.add_argument("--pseed", type=int, default=1)
    a = ap.parse_args()
    cfgs = []
    for c in a.cfg:
        tag, _, rest = c.partition(":")
        cfgs.append((tag, dict(kv.split("=", 1) for kv in rest.split())))
    samples = core.load_jsonl(a.data)[: a.n or None]
    ref = {p["i"]: p for p in core.load_jsonl(os.path.join(a.ref, "preds.jsonl"))}
    model, tok = core.load_model()
    comps = []
    for tag, env in cfgs:
        mod = load_mod(a.sub, env)
        core.seed_all(0)
        comps.append((tag, mod.KVCompressor(model, tok)))
    stats = {tag: {"orig": 0, "comp": 0, "score": 0.0, "ref": 0.0, "same": 0, "lost": [], "max_t": 0.0}
             for tag, _ in cfgs}
    os.makedirs("runs/sweeps", exist_ok=True)
    predf = open(f"runs/sweeps/{a.name}_preds.jsonl", "w")   # full per-item outputs for error analysis
    only = set(a.tasks.split(",")) if a.tasks else None
    for i, s in enumerate(samples):
        if only is not None and s["task"] not in only:
            continue
        if a.skip_tasks and s["task"] in a.skip_tasks.split(","):
            continue
        if i < a.start:
            continue
        pre_ids, feed = core.build_parts(tok, s)
        shared_cache = {}   # lets compressors reuse expensive lookahead across configs (local sweep only)
        base = None
        for tag, comp in comps:
            torch.cuda.synchronize(); t0 = time.time()
            if hasattr(comp, "observe_prefill") or base is None or comp.query_window != base[2]:
                kv, queries, _ = core.prefill(model, comp, pre_ids)
                if a.perturb > 0:
                    g = torch.Generator(device="cuda").manual_seed(a.pseed * 100003 + i)
                    kv = [tuple((x.float() * (1 + a.perturb * torch.randn(x.shape, generator=g, device="cuda"))).to(x.dtype)
                                for x in layer) for layer in kv]
                if not hasattr(comp, "observe_prefill"):
                    base = (kv, queries, comp.query_window)
            else:
                kv, queries = base[0], base[1]
            info = {"input_ids": pre_ids, "context_length": pre_ids.shape[1], "query_window": queries[0].shape[2],
                    "_cache": shared_cache}
            obj = comp.compress(kv, queries, info)
            core.check_hooks(model)
            blob = core.serialize(obj)
            orig = sum(k.numel() * k.element_size() * 2 for k, _ in kv)
            del obj
            restored = comp.decompress(torch.load(io.BytesIO(blob), weights_only=False))
            if a.perturb > 0:
                g2 = torch.Generator(device="cuda").manual_seed(a.pseed * 100019 + i)
                restored = [tuple((x.float() * (1 + a.perturb * torch.randn(x.shape, generator=g2, device=x.device))).to(x.dtype)
                                  if (torch.is_tensor(x) and x.is_floating_point()) else x for x in item) for item in restored]
            out = core.generate(model, tok, restored, pre_ids.shape[1], feed, int(s["max_new_tokens"]))
            torch.cuda.synchronize(); t = time.time() - t0
            text = tok.decode(out, skip_special_tokens=True)
            sc = core.score(text, s["answer"], s["task"])
            st = stats[tag]
            st["orig"] += orig; st["comp"] += len(blob); st["score"] += sc; st["ref"] += ref[i]["score"]
            st["same"] += int(text == ref[i]["pred"]); st["max_t"] = max(st["max_t"], t)
            if sc < ref[i]["score"]:
                st["lost"].append((i, s["task"], ref[i]["score"], round(sc, 2)))
            predf.write(json.dumps({"tag": tag, "i": i, "task": s["task"], "pred": text, "score": sc,
                                    "ref_score": ref[i]["score"], "orig": orig, "comp": len(blob), "t": t}) + "\n")
            predf.flush()
            print(f"[{tag}] {i:3d} {s['task']:16s} ratio={orig/len(blob):8.1f} score={sc:.2f}/{ref[i]['score']:.2f} "
                  f"t={t:5.1f}s | {text[:50]!r}", flush=True)
            del restored
        del base, kv, queries, shared_cache
        torch.cuda.empty_cache()
    os.makedirs("runs/sweeps", exist_ok=True)
    summ = {}
    for tag, env in cfgs:
        st = stats[tag]
        summ[tag] = {"env": env, "ratio": st["orig"] / st["comp"], "perf": 100 * st["score"] / st["ref"],
                     "same": st["same"], "n": len(samples), "max_t": st["max_t"], "lost": st["lost"]}
        print(f"== {a.name}/{tag} {env} ratio={summ[tag]['ratio']:.1f} perf={summ[tag]['perf']:.1f} "
              f"same={st['same']}/{len(samples)} max_t={st['max_t']:.1f}s lost={st['lost']}")
    json.dump(summ, open(f"runs/sweeps/{a.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
