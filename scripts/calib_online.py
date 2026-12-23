import json, collections, statistics
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
data = [json.loads(l) for l in open("data/holdout.jsonl")]
skip = {"niah_single_1", "vt"}
def load(f, tag):
    d = {}
    for l in open("runs/sweeps/%s_preds.jsonl" % f):
        r = json.loads(l)
        if r["tag"] == tag: d[r["i"]] = r
    return d
def combo(*parts):
    d = {}
    for f, t in parts: d.update(load(f, t))
    return d
subs = [("sub3 safe25", combo(("H_v8_1", "safe25")), 99.66),
        ("#486 mid_ev23", combo(("H_v11_midk", "mid_ev23a6")), 86.89),
        ("#504 kmvs20", combo(("H_jyun_v13_kmvs20", "jv13_kmvs20")), 97.89),
        ("#510 kmvs18", combo(("H_jyun_v13_kmvs18", "jv13_kmvs18")), 92.06),
        ("#611 sub9", combo(("H_v14_comp", "pc03_20"), ("H_v16", "c03")), 94.59),
        ("sub10", combo(("H_v14_comp", "pc03_20"), ("H_v16", "c1")), None),
        ("#820 sub11", combo(("H_facts", "f2c15")), 90.58)]
ids = [i for i, s in enumerate(data) if s["task"] not in skip]
struct_t = {"niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multiquery", "niah_multivalue"}
print("%-14s %5s %6s %6s %6s %6s %6s %5s %6s | %s" % ("sub", "n", "pool", "strict", "taskavg", "hard", "needle", "trunc", "online", "lost by task"))
for name, d, onl in subs:
    rs = [d[i] for i in ids if i in d]
    ref = sum(r["ref_score"] for r in rs)
    pool = 100 * sum(r["score"] for r in rs) / ref
    strict = 100 * sum(min(r["score"], r["ref_score"]) for r in rs) / ref
    bt = collections.defaultdict(list)
    for r in rs: bt[r["task"]].append(r)
    tavg = statistics.mean(100 * sum(r["score"] for r in v) / max(1e-9, sum(r["ref_score"] for r in v)) for v in bt.values() if sum(r["ref_score"] for r in v) > 0)
    def grp(sel):
        g = [r for r in rs if sel(r["task"])]; rf = sum(r["ref_score"] for r in g)
        return 100 * sum(min(r["score"], r["ref_score"]) for r in g) / max(rf, 1e-9)
    trunc = sum(1 for r in rs if len(tok(r["pred"], add_special_tokens=False).input_ids) >= data[r["i"]]["max_new_tokens"] - 1)
    lost = collections.Counter(r["task"] for r in rs if r["score"] < r["ref_score"] - 1e-9)
    print("%-14s %5d %6.1f %6.1f %6.1f %6.1f %6.1f %5d %6s | %s" % (name, len(rs), pool, strict, tavg, grp(lambda t: t not in struct_t), grp(lambda t: t in struct_t), trunc, onl if onl else "?", dict(lost)))
