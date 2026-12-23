"""mk2/mk3 list items with the repeated statement lines rewritten to KEY: VALUE (first 2 statements kept verbatim).
Writes two jsonl files with identical items: original and rewritten context. usage: python -m kvh.make_mkfmt N_PER_LEN"""
import json, re, sys, random
import pandas as pd
from transformers import AutoTokenizer
RE = re.compile(r"One of the special magic (\w+) for ([^\n]{1,200}?) is: ([^\n]{1,100}?)\.")
KV = 0
def rewrite(ctx):
    ms = list(RE.finditer(ctx))
    if len(ms) < 15: return None
    out, last = [], 0
    for k, m in enumerate(ms):
        out.append(ctx[last:m.start()])
        out.append(m.group(0) if k < KV else "%s: %s" % (m.group(2), m.group(3)))
        last = m.end()
    out.append(ctx[last:])
    return "".join(out)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
n = int(sys.argv[1]); KV = int(sys.argv[2]) if len(sys.argv) > 2 else 0
orig, new = [], []
for L in ("4096", "8192", "16384"):
    df = pd.read_parquet("data/ruler/%s/test-00000-of-00001.parquet" % L)
    for t in ("niah_multikey_2", "niah_multikey_3"):
        rows = df[df.task == t].sample(n=n, random_state=11)
        for _, r in rows.iterrows():
            ctx2 = rewrite(r["context"])
            if ctx2 is None: continue
            ans = list(r["answer"]) if not isinstance(r["answer"], str) else [r["answer"]]
            base = {"question": r["question"], "answer": ans, "task": t, "max_new_tokens": int(r["max_new_tokens"]), "len": L}
            orig.append(dict(base, context=r["context"])); new.append(dict(base, context=ctx2))
for p, rows in (("data/mkfmt_orig.jsonl", orig), ("data/mkfmt_new.jsonl", new)):
    with open(p, "w") as f:
        for o in rows: f.write(json.dumps(o) + "\n")
a = [len(tok(o["context"]).input_ids) for o in orig]; b = [len(tok(o["context"]).input_ids) for o in new]
print(len(orig), "items; tokens orig mean %.0f -> new mean %.0f (x%.2f)" % (sum(a) / len(a), sum(b) / len(b), sum(b) / sum(a)))
print(new[0]["context"][:400]); print("Q:", new[0]["question"][-200:], "A:", new[0]["answer"])
