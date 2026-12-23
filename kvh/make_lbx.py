"""Extra LongBench(-E) QA validation set (hypothesis: hidden other items are LongBench-style long-doc QA).
Official LongBench prompts; context = everything before the final instruction+question block (fed after decompress).
Keeps 4k-16k Qwen tokens, skips items already in lb30. usage: python -m kvh.make_lbx data/lbx.jsonl"""
import json, sys, random
from transformers import AutoTokenizer
P = {
 "multidoc": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}",
              "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
 "multifieldqa_en": ("Read the following text and answer briefly.\n\n{context}",
              "Now, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
 "qasper": ("You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}",
              "Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"),
}
SRC = [("2wikimqa_e", "multidoc", 14, 32), ("musique", "multidoc", 10, 32), ("hotpotqa_e", "multidoc", 8, 32),
       ("multifieldqa_en_e", "multifieldqa_en", 8, 64), ("qasper_e", "qasper", 8, 64)]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
seen = {json.loads(l)["context"][-200:] for l in open("data/lb30.jsonl")}
out = []
for name, kind, n, mnt in SRC:
    rows = [json.loads(l) for l in open("ext/longbench/data/%s.jsonl" % name)]
    random.Random(7).shuffle(rows)
    got = 0
    for r in rows:
        if got >= n: break
        a, b = P[kind]
        ctx, q = a.format(context=r["context"]), b.format(input=r["input"])
        L = len(tok(ctx + "\n\n" + q).input_ids)
        if not 4000 <= L <= 15500 or ctx[-200:] in seen: continue
        ans = [x.strip() for x in r["answers"] if x.strip()]
        if not ans or (kind == "qasper" and all(len(x) > 40 for x in ans)): continue
        out.append({"context": ctx, "question": q, "answer": ans, "task": "qa_lb_" + (name[:-2] if name.endswith("_e") else name), "max_new_tokens": mnt, "n_tokens": L, "src": r.get("_id", "")})
        got += 1
with open(sys.argv[1], "w") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
import collections; print(len(out), collections.Counter(o["task"] for o in out), "tokens", min(o["n_tokens"] for o in out), max(o["n_tokens"] for o in out))
