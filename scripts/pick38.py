import json, os
def load(f, tag):
    p = "runs/sweeps/%s_preds.jsonl" % f
    d = {}
    if os.path.exists(p):
        for r in map(json.loads, open(p)):
            if r["tag"] == tag: d[r["i"]] = r["score"]
    return d
sets = ["holdout", "dev", "final", "holdoutp"]
ref = {D: load("VAL_sub37_%s" % D, "x") for D in sets}
choice = "none"
for tag, h in (("nh50", "0.5"), ("nh75", "0.75")):
    ok, tot, tref = True, 0.0, 0.0
    for D in sets:
        x, r = load("NH50_%s" % D, tag), ref[D]
        ii = [i for i in r if i in x]
        if len(ii) < len(r) or not r: ok = False
        a, b = sum(x[i] for i in ii), sum(r[i] for i in ii)
        tot += a; tref += b
        if a < b - 0.75: ok = False
        print(tag, D, len(ii), a, b)
    print(tag, "total", tot, "sub37", tref, "ok", ok)
    if ok and tot >= tref:
        choice = h
        break
print("CHOICE", choice)
open("logs/pick38.txt", "w").write(choice)
