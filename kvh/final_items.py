"""per-item ratio/score table across run_eval runs on a data set.  python -m kvh.final_items DATA REFRUN RUN..."""
import json
import sys

data, ref, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
D = [json.loads(l) for l in open(data)]
R = {json.loads(l)["i"]: json.loads(l)["score"] for l in open(f"{ref}/preds.jsonl")}
M = {n: {m["i"]: m["orig_bytes"] / m["comp_bytes"] for m in json.load(open(f"{n}/meta_compress.json"))} for n in runs}
P = {n: {json.loads(l)["i"]: json.loads(l)["score"] for l in open(f"{n}/preds.jsonl")} for n in runs}
print("  i task             len   ref | " + " | ".join("%22s" % n.split("/")[-1][-14:] for n in runs))
for i, d in enumerate(D):
    jump = M[runs[1]][i] / M[runs[0]][i] if len(runs) > 1 else 1.0
    if any(abs(P[n][i] - R[i]) > 1e-9 for n in runs) or d["task"] in ("niah_single_1", "vt") or jump > 1.6:
        cells = " | ".join("%14.1fx %5.2f" % (M[n][i], P[n][i]) for n in runs)
        print("%3d %-16s %5d %5.2f | %s" % (i, d["task"], d["len_cfg"], R[i], cells))
