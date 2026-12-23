"""Summarize HOLDOUT-70 (non-repetitive) sweep lines: python -m kvh.h70 LOG TAG [TAG ...]  (token-weighted ratio, perf, strict, losses)"""
import json
import re
import sys


def main(log, *tags):
    H = [json.loads(l) for l in open("data/holdout.jsonl")]
    for t in tags:
        r = {}
        for l in open(log):
            m = re.match(r"\[(\S+)\]\s+(\d+)\s+(\S+)\s+ratio=\s*([\d.]+)\s+score=([\d.]+)/([\d.]+)", l)
            if m and m.group(1) == t and H[int(m.group(2))]["task"] not in ("niah_single_1", "vt"):
                r[int(m.group(2))] = (m.group(3), float(m.group(4)), float(m.group(5)), float(m.group(6)))
        if not r:
            print(f"{t:14s} (no lines)")
            continue
        T = {i: H[i]["n_tokens"] for i in r}
        ratio = sum(T.values()) / sum(T[i] / r[i][1] for i in r)
        s = sum(v[2] for v in r.values()); ref = sum(v[3] for v in r.values()); st = sum(min(v[2], v[3]) for v in r.values())
        lost = [(i, v[0]) for i, v in sorted(r.items()) if v[2] < v[3] - 1e-9]
        print(f"{t:14s} n={len(r)} ratio70={ratio:5.1f}x perf={100 * s / ref:5.1f} strict={100 * st / ref:5.1f} down={len(lost)} {lost}")


if __name__ == "__main__":
    main(*sys.argv[1:])
