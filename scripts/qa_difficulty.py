"""Per-item QA difficulty vs compress-time proxies (CPU only). Difficulty = smallest keep level from which the item
stays correct at every higher level (k03..k20 sweeps). Proxies from the cached KVzip scores [L,8,M]."""
import json, hashlib, os, collections, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
LV = [("k03", .03), ("k05", .05), ("k07", .07), ("k10", .10), ("k12", .12), ("k15", .15), ("k17", .17), ("k20", .20)]


def pre_ids(s):
    content = s["context"].rstrip() + "\n\n" + s["question"].strip()
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    cut = text.index(s["context"].rstrip()) + len(s["context"].rstrip())
    return tok(text[:cut], return_tensors="pt", add_special_tokens=False).input_ids


rows = []
for data, sw, tasks in (("data/lb30.jsonl", ("OKEEP_lb30", "LOWK_lb30"), None), ("data/holdout.jsonl", ("OKEEP_holdout", "LOWK_holdout"), ("qa_1", "qa_2"))):
    S = [json.loads(l) for l in open(data)]
    res = collections.defaultdict(dict)
    for f in sw:
        for r in map(json.loads, open("runs/sweeps/%s_preds.jsonl" % f)):
            res[r["i"]][r["tag"]] = r
    for i, s in enumerate(S):
        if tasks and s["task"] not in tasks: continue
        if i not in res or len(res[i]) < 8: continue
        if res[i]["k20"]["ref_score"] < 0.5: continue          # uncompressed already wrong: uninformative
        ok = [res[i][t]["score"] >= 0.5 for t, _ in LV]
        need = None
        for j in range(len(LV)):
            if all(ok[j:]):
                need = LV[j][1]; break
        ids = pre_ids(s)
        zp = "runs/zcache/%s_2048.pt" % hashlib.sha1(ids.numpy().tobytes()).hexdigest()
        if not os.path.exists(zp):
            continue
        sc = torch.load(zp, map_location="cpu").float()
        flat = sc.flatten().sort(descending=True).values
        n = flat.numel()
        tot = flat.sum()
        pr = {"M": sc.shape[-1], "above_tau": float((flat >= 0.006).float().mean())}
        for q in (.05, .10, .20):
            pr["mass%02d" % int(q * 100)] = float(flat[: int(q * n)].sum() / tot)
            pr["thr%02d" % int(q * 100)] = float(flat[int(q * n)])
        rows.append((s["task"], need, pr))
print("items", len(rows), "need distribution", collections.Counter(r[1] for r in rows))
keys = list(rows[0][2].keys())
import math
def spearman(a, b):
    ra = {v: k for k, v in enumerate(sorted(range(len(a)), key=lambda x: a[x]))}
    rb = {v: k for k, v in enumerate(sorted(range(len(b)), key=lambda x: b[x]))}
    n = len(a); d = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return 1 - 6 * d / (n * (n * n - 1))
need = [r[1] if r[1] is not None else 0.25 for r in rows]
for k in keys:
    print("%-10s spearman vs needed keep %+.2f" % (k, spearman([r[2][k] for r in rows], need)))
for t, nd, pr in sorted(rows, key=lambda r: (r[1] or 1)):
    print("%-24s need %-5s M %5d above_tau %.3f mass10 %.3f mass20 %.3f thr20 %.4f" % (t, nd, pr["M"], pr["above_tau"], pr["mass10"], pr["mass20"], pr["thr20"]))
