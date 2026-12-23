"""Summarize a sweep log: perf, strict (losses-only), flips, max time, per-task / per-length.
  python -m kvh.summarize LOG DATA.jsonl"""
import collections
import json
import re
import sys

log, data = sys.argv[1], sys.argv[2]
H = [json.loads(l) for l in open(data)]
st = collections.OrderedDict()
for l in open(log):
    m = re.match(r"\[(\w+)\]\s+(\d+)\s+(\S+)\s+ratio=\s*([\d.]+)\s+score=([\d.]+)/([\d.]+)\s+t=\s*([\d.]+)s", l)
    if not m:
        continue
    tag, i, task = m.group(1), int(m.group(2)), m.group(3)
    s, r, t = float(m.group(5)), float(m.group(6)), float(m.group(7))
    a = st.setdefault(tag, {"s": 0, "r": 0, "loss": 0, "down": 0, "up": 0, "mt": 0,
                            "task": collections.defaultdict(lambda: [0, 0]), "len": collections.defaultdict(lambda: [0, 0])})
    a["s"] += s; a["r"] += r; a["loss"] += max(0, r - s)
    a["down"] += s < r - 1e-9; a["up"] += s > r + 1e-9; a["mt"] = max(a["mt"], t)
    a["task"][task][0] += s; a["task"][task][1] += r
    a["len"][H[i]["len_cfg"]][0] += s; a["len"][H[i]["len_cfg"]][1] += r
for tag, a in st.items():
    r = a["r"]
    print(f"{tag:8s} perf={100 * a['s'] / r:5.1f} strict={100 * (r - a['loss']) / r:5.1f} down={a['down']} up={a['up']} max_t={a['mt']:.1f}s")
    print("    tasks off:", " ".join(f"{k}={100 * v[0] / v[1]:.0f}" for k, v in sorted(a["task"].items())
                                  if v[1] > 0 and abs(v[0] - v[1]) > 1e-9))
    print("    by length:", " ".join(f"{k}={100 * v[0] / v[1]:.1f}" for k, v in sorted(a["len"].items())))
