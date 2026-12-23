"""Offline document recall. Read public validation annotations for scoring only."""
from collections import Counter, defaultdict
import json
import random
import statistics
import time

import pyarrow.parquet as pq

from kvh.qa_cluster import parse_documents, rank_documents


def report(name, results):
    if not results:
        print(name, "no matching samples")
        return
    count = len(results)
    print(name, "n", count, "both@5/10/15/20", [sum(r[0] <= k for r in results) for k in (5,10,15,20)],
          "original-docs@10", round(statistics.mean(r[1] for r in results),2),
          "top10 text share", round(statistics.mean(r[2] for r in results),3),
          "median ms", round(statistics.median(r[3] for r in results),2),
          "max ms", round(max(r[3] for r in results),2))


def measure(docs, record):
    start = time.perf_counter()
    order, _ = rank_documents(docs)
    elapsed = 1000 * (time.perf_counter() - start)
    group = set(record["context"]["title"])
    support = set(record["supporting_facts"]["title"])
    ranks = {docs[i][0]:rank for rank,i in enumerate(order,1)}
    if not support or not support <= ranks.keys():
        return None
    sizes = [len(d[0])+len(d[1]) for d in docs]
    return (max(ranks[t] for t in support),sum(ranks.get(t, 999)<=10 for t in group),
            sum(sizes[i] for i in order[:10])/sum(sizes),elapsed)


def main():
    records = pq.read_table("runs/hotpot_dev.parquet", columns=["context", "supporting_facts", "type"]).to_pylist()
    index = defaultdict(set)
    pool = {}
    for i, record in enumerate(records):
        for title, sentences in zip(record["context"]["title"], record["context"]["sentences"]):
            index[title].add(i)
            pool[title] = "".join(sentences)
    for split in ("dev","holdout","final"):
        results = []
        with open("data/" + split + ".jsonl") as handle:
            for i, sample in enumerate(map(json.loads,handle)):
                if sample["task"] not in ("qa_1","qa_2"):
                    continue
                docs = parse_documents(sample["context"])
                if sample["task"] == "qa_1":
                    if docs:
                        print("qa_1 parsed as titled",split,i)
                    continue
                matches = Counter(j for t in {d[0] for d in docs} for j in index[t])
                matched = [j for j,n in matches.items() if n==10]
                if len(matched)!=1:
                    print("ambiguous",split,i,len(matched))
                    continue
                r = measure(docs, records[matched[0]])
                if r:
                    print(split,i,len(docs),"last support rank",r[0],"original docs in top 10",r[1])
                    results.append(r)
        report(split,results)
    rng = random.Random(963)
    titles = list(pool)
    for length in (30,60,120):
        results = []
        for record in rng.sample(records,200):
            own = dict(zip(record["context"]["title"],map("".join,record["context"]["sentences"])))
            if len(own)!=10:
                continue
            while len(own)<length:
                t = rng.choice(titles)
                own.setdefault(t,pool[t])
            docs=list(own.items())
            rng.shuffle(docs)
            r = measure(docs,record)
            if r:
                results.append(r)
        report(f"synthetic-{length}",results)


if __name__ == "__main__":
    main()
