"""Calibration set from RULER, disjoint from dev/quick/holdout (by src id). Used only to fit step allocation.
python -m kvh.make_calib  -> data/calib.jsonl (1 per task per length where available)
"""
import json, random
import pandas as pd
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
used = set()
for name in ("dev", "quick", "holdout"):
    for l in open(f"data/{name}.jsonl"):
        used.add(json.loads(l)["src"])
rng = random.Random(4242)
PER = 1
rows = []
for L in (4096, 8192, 16384):
    df = pd.read_parquet(f"data/ruler/{L}/test-00000-of-00001.parquet")
    for task, g in df.groupby("task"):
        idx = list(g.index); rng.shuffle(idx)
        picked = 0
        for j in idx:
            if f"{L}/{j}" in used:
                continue
            r = df.loc[j]
            content = r.context.rstrip() + "\n\n" + r.question.strip()
            n = len(tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False))
            if not (4000 <= n <= 16384):
                continue
            rows.append({"context": r.context, "question": r.question, "answer": list(r.answer),
                         "task": task, "max_new_tokens": int(r.max_new_tokens), "len_cfg": L,
                         "n_tokens": n, "src": f"{L}/{j}"})
            picked += 1
            if picked == PER:
                break
rng.shuffle(rows)
with open("data/calib.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
ns = [r["n_tokens"] for r in rows]
print("calib", len(rows), "tokens min/mean/max", min(ns), sum(ns) // len(ns), max(ns))
assert not (used & {r["src"] for r in rows})
