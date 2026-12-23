# usage: python -m kvh.comb DATA SKIP_TASKS LOG:CFG [LOG:CFG ...]  (later runs override earlier items)
# combine per-item results: items of the new run (log:cfg) replace those of the base run; prints aggregate ratio/perf
import json, re, sys
data, skip = sys.argv[1], set(sys.argv[2].split(",")) if sys.argv[2] else set()
runs = sys.argv[3:]          # "log:cfg" ..., later ones override earlier
S = [json.loads(l) for l in open(data)]
res = {}
pat = re.compile(r"^\[(\S+)\]\s+(\d+)\s+(\S+)\s+ratio=\s*([\d.]+)\s+score=([\d.]+)/([\d.]+)")
for r in runs:
    log, cfg = r.rsplit(":", 1)
    for line in open(log):
        m = pat.match(line)
        if m and m.group(1) == cfg:
            res[int(m.group(2))] = (m.group(3), float(m.group(4)), float(m.group(5)), float(m.group(6)))
items = [(i, s) for i, s in enumerate(S) if s["task"] not in skip]
miss = [i for i, _ in items if i not in res]
tot_o = sum(s["n_tokens"] for i, s in items if i in res)
tot_c = sum(s["n_tokens"] / res[i][1] for i, s in items if i in res)
sc = [res[i][2] for i, _ in items if i in res]; rf = [res[i][3] for i, _ in items if i in res]
per = {}
for i, s in items:
    if i in res: per.setdefault(s["task"], []).append(res[i])
print("n=%d missing=%d ratio=%.1f perf=%.1f (sum score %.1f / ref %.1f)" % (len(sc), len(miss), tot_o / tot_c, 100 * sum(sc) / max(1e-9, sum(rf)), sum(sc), sum(rf)))
for t, v in sorted(per.items()):
    print("  %-16s n=%d ratio~%.0f score %.1f/%.1f" % (t, len(v), len(v) / sum(1 / x[1] for x in v), sum(x[2] for x in v), sum(x[3] for x in v)))
