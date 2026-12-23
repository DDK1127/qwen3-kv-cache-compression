"""python runs/val_report.py NAME -> per-set comparison of VAL_NAME_* against the sub25 baselines."""
import sys, json, collections, os
N = sys.argv[1]
def load(f, tag=None):
    p = "runs/sweeps/%s_preds.jsonl" % f
    if not os.path.exists(p): return {}
    d = collections.defaultdict(dict)
    for r in map(json.loads, open(p)): d[r["tag"]][r["i"]] = r
    return d.get(tag, {}) if tag else d
base = {"holdout": ("TPLT_holdout", "base"), "dev": ("TPLT_dev", "base"), "final": ("TPLT_final", "base"), "holdoutp": ("TPLT_holdoutp", "base"),
        "mk2a": ("MKF_orig", "sub25"), "mk2b": ("VAL36_mk2b", "base"), "mk2p": ("VAL36_mk2p", "base")}
tot = [0, 0, 0, 0]
for k, (bf, bt) in base.items():
    x, b = load("VAL_%s_%s" % (N, k), "x"), load(bf, bt)
    ii = [i for i in x if i in b]
    if not ii: print("%-9s -" % k); continue
    s, sb = sum(x[i]["score"] for i in ii), sum(b[i]["score"] for i in ii)
    c, cb = sum(x[i]["comp"] for i in ii), sum(b[i]["comp"] for i in ii)
    tot[0] += s; tot[1] += sb
    print("%-9s n=%2d score %.2f vs sub25 %.2f  bytes x%.3f  lost %s  gained %s" % (k, len(ii), s, sb, c / cb,
          [(i, x[i]["task"][5:]) for i in ii if x[i]["score"] < b[i]["score"]], [(i, x[i]["task"][5:]) for i in ii if x[i]["score"] > b[i]["score"]]))
print("TOTAL score %.2f vs sub25 %.2f" % (tot[0], tot[1]))
