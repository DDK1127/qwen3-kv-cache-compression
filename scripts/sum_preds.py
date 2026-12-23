import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows: by[r["tag"]].append(r)
def summ(rs, sel=lambda r: True):
    rs = [r for r in rs if sel(r)]
    o = sum(r["orig"] for r in rs); c = sum(r["comp"] for r in rs)
    ref = sum(r["ref_score"] for r in rs); st = sum(min(r["score"], r["ref_score"]) for r in rs); pf = sum(r["score"] for r in rs)
    return o / max(c, 1), 100 * st / max(ref, 1e-9), 100 * pf / max(ref, 1e-9), len(rs), max(r["t"] for r in rs)
half = {"qa_1", "qa_2", "fwe", "cwe", "niah_multikey_2", "niah_multikey_3"}
for t, rs in by.items():
    a = summ(rs); b = summ(rs, lambda r: r["task"] in half); c = summ(rs, lambda r: r["task"] not in half)
    lost = [(r["i"], r["task"], round(r["score"], 2), round(r["ref_score"], 2)) for r in rs if r["score"] < r["ref_score"] - 1e-9]
    print("%-8s n=%d %6.1fx strict %5.1f perf %5.1f max_t %4.1fs | hard %6.1fx %5.1f | niah %6.1fx %5.1f | lost %s" % (t, a[3], a[0], a[1], a[2], a[4], b[0], b[1], c[0], c[1], lost))
