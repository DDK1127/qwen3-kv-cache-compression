"""Feasibility of a self-generated-question check for per-sample keep (measurement only, nothing here is in a compressor).

Per sample: the model writes a few short questions about the context (full cache, question of the task NOT used);
it answers them with the full cache and with the restored cache at several keep fractions (real compress ->
torch.save -> decompress path). The real task question is also answered at each keep and scored as in the sweep.
Question: does "all self-questions answered the same as with the full cache" predict "the real question is not lost"?
  python -m kvh.selfq_feas --sub subs/v18 --data data/dev.jsonl --out runs/selfq_dev.jsonl --keeps 0.08,0.12,0.15 ENV=..
"""
import argparse
import io
import json
import re

import torch

from kvh import core
from kvh.sweep import load_mod

QPROMPT = ("\n\nWrite 4 short questions about the text above, one per line, each answerable with a few words "
           "copied from the text. Output only the questions.")


def norm(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def same(a, b):
    a, b = norm(a), norm(b)
    return bool(a) and bool(b) and (a == b or a in b or b in a)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--data", default="data/dev.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keeps", default="0.08,0.12,0.15")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("env", nargs="*")
    a = ap.parse_args()
    env = dict(x.split("=", 1) for x in a.env)
    keeps = [float(x) for x in a.keeps.split(",")]
    model, tok = core.load_model()
    comps = []
    for r in keeps:
        mod = load_mod(a.sub, dict(env, KVC_KEEP=str(r)))
        core.seed_all(0)
        comps.append((r, mod.KVCompressor(model, tok)))
    text = tok.apply_chat_template([{"role": "user", "content": "@@@@"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    suffix = tok(text.split("@@@@")[1], add_special_tokens=False).input_ids
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    out = open(a.out, "w")
    recs = []
    for i, s in enumerate(core.load_jsonl(a.data)[: a.n or None]):
        pre, feed = core.build_parts(tok, s)
        T = pre.shape[1]
        kv, queries, _ = core.prefill(model, comps[0][1], pre)
        full = [(k, v) for k, v in kv]
        qtxt = tok.decode(core.generate(model, tok, full, T, enc(QPROMPT) + suffix, 120))
        qs = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", l).strip() for l in qtxt.split("\n")]
        qs = [q for q in qs if q.endswith("?") and len(q) > 8][:4]
        qfeeds = [enc("\n\n" + q + " Answer in a few words.") + suffix for q in qs]
        ref_q = [tok.decode(core.generate(model, tok, full, T, f, 24)) for f in qfeeds]
        ref_real = core.score(tok.decode(core.generate(model, tok, full, T, feed, int(s["max_new_tokens"]))),
                              s["answer"], s["task"])
        shared = {}
        for r, comp in comps:
            info = {"input_ids": pre, "context_length": T, "query_window": queries[0].shape[2], "_cache": shared}
            with torch.no_grad():
                blob = core.serialize(comp.compress(kv, queries, info))
                restored = comp.decompress(torch.load(io.BytesIO(blob), weights_only=False))
            real = core.score(tok.decode(core.generate(model, tok, restored, T, feed, int(s["max_new_tokens"]))),
                              s["answer"], s["task"])
            match = [same(tok.decode(core.generate(model, tok, restored, T, f, 24)), rq) for f, rq in zip(qfeeds, ref_q)]
            orig = sum(k.numel() + v.numel() for k, v in kv) * 2
            rec = {"i": i, "task": s["task"], "keep": r, "T": T, "ratio": orig / len(blob), "real": real,
                   "ref_real": ref_real, "nq": len(qs), "match": sum(match) / max(1, len(match)), "qs": qs}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            recs.append(rec)
            del restored
        print("[%d] %-16s T=%6d nq=%d " % (i, s["task"], T, len(qs)) + " ".join(
            "k%.2f:real=%.2f/%.2f match=%.2f" % (x["keep"], x["real"], x["ref_real"], x["match"]) for x in recs[-len(comps):]),
            flush=True)
        del kv, queries, full
        torch.cuda.empty_cache()
    # predictor quality: does the self-check agreement separate lost from kept real answers?
    print("\n== per keep: AUC(match predicts real not lost), lost / n")
    for r in keeps:
        rs = [x for x in recs if x["keep"] == r]
        ok = [x["match"] for x in rs if x["real"] >= x["ref_real"] - 1e-9]
        bad = [x["match"] for x in rs if x["real"] < x["ref_real"] - 1e-9]
        print("  keep %.2f  AUC %.3f  lost %d/%d  mean match ok %.2f bad %.2f" % (
            r, auc(ok, bad), len(bad), len(rs), sum(ok) / max(1, len(ok)), sum(bad) / max(1, len(bad))))
    # policy: lowest keep whose self-check fully agrees, else the largest keep
    by = {}
    for x in recs:
        by.setdefault(x["i"], {})[x["keep"]] = x
    for name, pick in [("fixed %.2f" % keeps[-1], lambda d: d[keeps[-1]]),
                       ("self-check", lambda d: next((d[r] for r in keeps if d[r]["match"] >= 1.0 and d[r]["nq"] >= 2), d[keeps[-1]]))]:
        ch = [pick(d) for d in by.values()]
        ref = sum(x["ref_real"] for x in ch)
        strict = 100 * sum(min(x["real"], x["ref_real"]) for x in ch) / max(ref, 1e-9)
        bytes_ = sum(x["T"] / x["ratio"] for x in ch)
        print("  policy %-12s strict %.1f  relative size %.3f  keep mix %s" % (
            name, strict, bytes_ / sum(d[keeps[-1]]["T"] / d[keeps[-1]]["ratio"] for d in by.values()),
            {r: sum(1 for x in ch if x["keep"] == r) for r in keeps}))


if __name__ == "__main__":
    main()
