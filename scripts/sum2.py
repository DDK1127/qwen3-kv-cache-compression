import json, sys, collections
# usage: sum2.py PREDS [--struct]  per-tag ratio / pooled perf / strict; struct-hit split by item ratio > 150 on the first tag
rows = [json.loads(l) for l in open(sys.argv[1])]
tags = list(dict.fromkeys(r["tag"] for r in rows))
first = {r["i"]: r for r in rows if r["tag"] == tags[0]}
grp = {i: ("struct" if r["orig"] / r["comp"] > 150 else "other") for i, r in first.items()}
for t in tags:
    rs = [r for r in rows if r["tag"] == t]
    out = []
    for g in ("all", "struct", "other"):
        x = [r for r in rs if g == "all" or grp.get(r["i"]) == g]
        if not x: continue
        ref = sum(r["ref_score"] for r in x)
        out.append("%s n=%d %.1fx perf %.1f strict %.1f" % (g, len(x), sum(r["orig"] for r in x) / sum(r["comp"] for r in x),
                   100 * sum(r["score"] for r in x) / max(ref, 1e-9), 100 * sum(min(r["score"], r["ref_score"]) for r in x) / max(ref, 1e-9)))
    lost = [(r["i"], r["task"], round(r["score"], 2)) for r in rs if r["score"] < r["ref_score"] - 1e-9]
    print("%-8s %s | lost %s" % (t, " | ".join(out), lost))
