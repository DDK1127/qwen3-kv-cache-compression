"""Build dev sets from RULER (simonjegou/ruler) filtered to 4k-16k Qwen3 tokens.
dev.jsonl  : per_task samples from each length (4k/8k/16k), shuffled
quick.jsonl: 26 samples (2 per task, mixed lengths) for fast iteration
"""
import json, random
import pandas as pd
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
rng = random.Random(1234)
PER_TASK = 2
rows = []
for L in (4096, 8192, 16384):
    df = pd.read_parquet(f"data/ruler/{L}/test-00000-of-00001.parquet")
    for task, g in df.groupby("task"):
        idx = list(g.index)
        rng.shuffle(idx)
        picked = 0
        for j in idx:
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
            if picked == PER_TASK * 2:  # extra pool for quick set
                break
dev = [r for k, r in enumerate(rows)]
rng.shuffle(dev)
by_task = {}
for r in dev:
    by_task.setdefault(r["task"], []).append(r)
main, quick = [], []
for t, rs in by_task.items():
    # dev: first PER_TASK per length; quick: 2 per task from the leftover, mixed lengths
    seen = {}
    for r in rs:
        c = seen.get(r["len_cfg"], 0)
        if c < PER_TASK:
            main.append(r); seen[r["len_cfg"]] = c + 1
        elif sum(1 for q in quick if q["task"] == t) < 2:
            quick.append(r)
rng.shuffle(main); rng.shuffle(quick)
for name, rs in (("dev", main), ("quick", quick)):
    with open(f"data/{name}.jsonl", "w") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ns = [r["n_tokens"] for r in rs]
    print(name, len(rs), "tokens min/mean/max", min(ns), sum(ns) // len(ns), max(ns))
