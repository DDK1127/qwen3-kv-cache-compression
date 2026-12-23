"""run_eval preds.jsonl -> sweep-style log lines (for kvh.boot / kvh.summarize).  python -m kvh.preds2log RUN REF DATA TAG OUT"""
import json
import sys

run, ref, data, tag, out = sys.argv[1:6]
R = {json.loads(l)["i"]: json.loads(l)["score"] for l in open(f"{ref}/preds.jsonl")}
D = [json.loads(l) for l in open(data)]
with open(out, "w") as f:
    for l in open(f"{run}/preds.jsonl"):
        p = json.loads(l)
        i = p["i"]
        f.write("[%s] %d %s ratio=1 score=%s/%s t= 0.0s\n" % (tag, i, D[i]["task"], p["score"], R[i]))
        if abs(p["score"] - R[i]) > 1e-9:
            print("changed:", i, D[i]["task"], D[i]["len_cfg"], D[i]["n_tokens"], R[i], "->", p["score"])
