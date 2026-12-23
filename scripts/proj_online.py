import json, sys
# usage: proj_online.py PREDS  -> per tag: struct/fallback part ratio + strict on holdout, projected online ratio
# projection anchored on sub10 (#616 online 173.43x): online bits = 0.77 fallback + 0.23 struct (from #616 mix)
def load(f, tag):
    return {r["i"]: r for r in map(json.loads, open("runs/sweeps/%s_preds.jsonl" % f)) if r["tag"] == tag}
s10 = load("H_v14_comp", "pc03_20"); s10.update(load("H_v16", "c1"))
part = {i: ("s" if r["orig"] / r["comp"] > 150 else "f") for i, r in s10.items()}
rows = [json.loads(l) for l in open(sys.argv[1])]
tags = list(dict.fromkeys(r["tag"] for r in rows))
def stat(d, ids):
    x = [d[i] for i in ids]; ref = sum(r["ref_score"] for r in x)
    return sum(r["orig"] for r in x) / sum(r["comp"] for r in x), 100 * sum(min(r["score"], r["ref_score"]) for r in x) / max(ref, 1e-9), 100 * sum(r["score"] for r in x) / max(ref, 1e-9)
ids0 = {r["i"] for r in rows}
for t in ["sub10"] + tags:
    d = s10 if t == "sub10" else {r["i"]: r for r in rows if r["tag"] == t}
    ids = sorted(i for i in d if i in ids0); S = [i for i in ids if part[i] == "s"]; F = [i for i in ids if part[i] == "f"]
    a, s, f = stat(d, ids), stat(d, S), stat(d, F)
    b10s, b10f = stat(s10, S)[0], stat(s10, F)[0]
    onl = 173.43 / (0.77 * b10f / f[0] + 0.23 * b10s / s[0])
    lost = [(i, d[i]["task"], round(d[i]["score"], 2)) for i in ids if d[i]["score"] < d[i]["ref_score"] - 1e-9]
    print("%-7s n=%d all %.1fx strict %.1f perf %.1f | struct %.0fx %.1f | fallback %.1fx %.1f | ONLINE-proj %.0fx | lost %s" % (t, len(ids), a[0], a[1], a[2], s[0], s[1], f[0], f[1], onl, lost))
