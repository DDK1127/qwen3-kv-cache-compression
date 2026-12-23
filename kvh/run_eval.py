"""Two-process local evaluation.
  python -m kvh.run_eval --sub subs/template --data data/dev.jsonl --out runs/ref
Stage 'compress' and stage 'decompress' run in separate processes, like the official grader.
"""
import argparse, json, os, subprocess, sys, time
import torch

from kvh import core


def stage_compress(a):
    samples = core.load_jsonl(a.data)[: a.n or None]
    model, tok = core.load_model()
    comp = core.load_submission(a.sub, model, tok)
    core.check_hooks(model)
    os.makedirs(os.path.join(a.out, "blobs"), exist_ok=True)
    meta = []
    for i, s in enumerate(samples):
        pre_ids, feed = core.build_parts(tok, s)
        n = pre_ids.shape[1] + len(feed)
        torch.cuda.synchronize(); t0 = time.time()
        kv, queries, logits = core.prefill(model, comp, pre_ids)
        info = {"input_ids": pre_ids, "context_length": pre_ids.shape[1],
                "query_window": queries[0].shape[2]}
        obj = comp.compress(kv, queries, info)
        core.check_hooks(model)
        blob = core.serialize(obj)
        torch.cuda.synchronize(); t1 = time.time()
        orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
        first = feed
        with open(os.path.join(a.out, "blobs", f"{i}.bin"), "wb") as f:
            f.write(blob)
        meta.append({"i": i, "n_tokens": n, "seq_len": pre_ids.shape[1], "orig_bytes": orig,
                     "comp_bytes": len(blob), "first": first, "t_compress": t1 - t0})
        if len(blob) > 2 * orig:
            raise RuntimeError("compressed object > 2x original")
        print(f"[C] {i:3d} n={n:6d} ratio={orig/len(blob):9.2f} t={t1-t0:5.2f}s", flush=True)
        del kv, queries, obj
        torch.cuda.empty_cache()
    json.dump(meta, open(os.path.join(a.out, "meta_compress.json"), "w"), indent=1)


def stage_decompress(a):
    samples = core.load_jsonl(a.data)[: a.n or None]
    meta = json.load(open(os.path.join(a.out, "meta_compress.json")))
    model, tok = core.load_model()
    comp = core.load_submission(a.sub, model, tok)
    core.check_hooks(model)
    preds = []
    for m, s in zip(meta, samples):
        blob = open(os.path.join(a.out, "blobs", f"{m['i']}.bin"), "rb").read()
        torch.cuda.synchronize(); t0 = time.time()
        obj = torch.load(__import__("io").BytesIO(blob), weights_only=False)
        restored = comp.decompress(obj)
        core.check_hooks(model)
        mnt = a.max_new_tokens or int(s.get("max_new_tokens", 128))
        out = core.generate(model, tok, restored, m["seq_len"], m["first"], mnt)
        torch.cuda.synchronize(); t1 = time.time()
        text = tok.decode(out, skip_special_tokens=True)
        sc = core.score(text, s["answer"], s["task"])
        preds.append({"i": m["i"], "task": s["task"], "pred": text, "score": sc,
                      "t_total": m["t_compress"] + t1 - t0})
        print(f"[D] {m['i']:3d} {s['task']:16s} score={sc:.2f} t={m['t_compress'] + t1 - t0:5.2f}s | {text[:70]!r}", flush=True)
        del restored, obj
        torch.cuda.empty_cache()
    with open(os.path.join(a.out, "preds.jsonl"), "w") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def summarize(a):
    meta = json.load(open(os.path.join(a.out, "meta_compress.json")))
    preds = core.load_jsonl(os.path.join(a.out, "preds.jsonl"))
    ratio = sum(m["orig_bytes"] for m in meta) / sum(m["comp_bytes"] for m in meta)
    res = {"ratio": ratio, "score_sum": sum(p["score"] for p in preds), "n": len(preds),
           "max_t": max(p["t_total"] for p in preds)}
    ref_path = os.path.join(a.ref, "preds.jsonl") if a.ref else None
    if ref_path and os.path.exists(ref_path):
        ref = {p["i"]: p for p in core.load_jsonl(ref_path)}
        ref_sum = sum(ref[p["i"]]["score"] for p in preds)
        res["ref_score_sum"] = ref_sum
        res["performance"] = 100 * res["score_sum"] / ref_sum if ref_sum else float("nan")
        res["same_text"] = sum(p["pred"] == ref[p["i"]]["pred"] for p in preds)
        lost = [(p["i"], p["task"], ref[p["i"]]["score"], p["score"]) for p in preds
                if p["score"] < ref[p["i"]]["score"]]
        res["lost"] = lost
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--data", default="data/dev.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="runs/ref")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--first-token", choices=["refeed", "prefill"], default="refeed")
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--stage", choices=["all", "compress", "decompress", "summary"], default="all")
    a = ap.parse_args()
    if a.stage == "compress":
        return stage_compress(a)
    if a.stage == "decompress":
        return stage_decompress(a)
    if a.stage == "summary":
        return summarize(a)
    base = [sys.executable, "-m", "kvh.run_eval"] + [x for x in sys.argv[1:]]
    for st in ("compress", "decompress"):
        r = subprocess.run(base + ["--stage", st])
        if r.returncode:
            sys.exit(f"stage {st} failed")
    summarize(a)


if __name__ == "__main__":
    main()
