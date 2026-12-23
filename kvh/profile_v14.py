"""Profile v14 configs: where the bytes go and what compress/decompress cost (no generation).

Per config over a spread of samples: blob split into K payload / V payload / stream headers / keep-mask /
gates / compensation / container; bits per kept element for K and V; per-layer K and V byte shares;
compress / decompress wall time and peak GPU memory; ratio by context-length bucket.
  python -m kvh.profile_v14 --sub subs/v14 --data data/holdout.jsonl --every 9 --cfg "tag:ENV=.." ...
"""
import argparse
import io
import time

import torch

from kvh import core
from kvh.sweep import load_mod


def nbytes(o):
    if isinstance(o, torch.Tensor):
        return o.numel() * o.element_size()
    if isinstance(o, dict):
        return sum(nbytes(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(nbytes(v) for v in o)
    return 0


def keep_counts(mod, obj, L, M):
    """kept entries per layer [L] (all tiers)."""
    if "bmap" in obj:
        m = mod.decode_mask(obj["bmap"], L * 8, M).view(L, 8, M)
    elif "keep" in obj:
        m = mod._unpackbits(obj["keep"], M).view(L, 8, M)
    else:
        key = "tmap" if "tmap" in obj else "gmap"
        m = mod.decode(obj[key], torch.full((L * 8,), M, dtype=torch.int32, device="cuda"), M).view(L, 8, M) != 0
    return m.sum((1, 2)).double().cpu()


def tiers(obj):
    for key in ("groups", "groups_lo"):
        if key in obj:
            yield obj[key]
    for t in obj.get("gtiers", []):
        yield t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="subs/v14")
    ap.add_argument("--data", default="data/holdout.jsonl")
    ap.add_argument("--every", type=int, default=9)
    ap.add_argument("--skip_tasks", default="niah_single_1,vt")
    ap.add_argument("--layer_group", type=int, default=2)
    ap.add_argument("--cfg", action="append", required=True)
    a = ap.parse_args()
    cfgs = []
    for c in a.cfg:
        tag, _, rest = c.partition(":")
        cfgs.append((tag, dict(kv.split("=", 1) for kv in rest.split())))
    model, tok = core.load_model()
    comps = []
    for tag, env in cfgs:
        mod = load_mod(a.sub, env)
        core.seed_all(0)
        comps.append((tag, mod, mod.KVCompressor(model, tok)))
    samples = [s for s in core.load_jsonl(a.data) if s["task"] not in a.skip_tasks.split(",")][::a.every]
    L = 36
    acc = {tag: {"orig": 0, "blob": 0, "Kp": torch.zeros(L, dtype=torch.float64), "Vp": torch.zeros(L, dtype=torch.float64),
                 "hdr": 0, "mask": 0, "gate": 0, "comp": 0, "kept": torch.zeros(L, dtype=torch.float64),
                 "tc": [], "td": [], "mem": 0, "len": {}} for tag, _ in cfgs}
    for i, s in enumerate(samples):
        pre, _ = core.build_parts(tok, s)
        T = pre.shape[1]
        M = T
        with torch.no_grad():
            kv, queries, _ = core.prefill(model, comps[0][2], pre)
            for tag, mod, comp in comps:
                r = acc[tag]
                info = {"input_ids": pre, "context_length": T, "query_window": queries[0].shape[2], "_cache": {}}
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                obj = comp.compress(kv, queries, info)
                torch.cuda.synchronize(); t1 = time.time()
                blob = core.serialize(obj)
                restored = comp.decompress(torch.load(io.BytesIO(blob), weights_only=False))
                torch.cuda.synchronize(); t2 = time.time()
                r["mem"] = max(r["mem"], torch.cuda.max_memory_allocated() / 2 ** 30)
                r["tc"].append(t1 - t0); r["td"].append(t2 - t1)
                orig = sum(k.numel() * k.element_size() * 2 for k, _ in kv)
                r["orig"] += orig; r["blob"] += len(blob)
                b = "S<7k" if T < 7000 else ("M7-12k" if T < 12000 else "L>12k")
                o, bl = r["len"].get(b, (0, 0)); r["len"][b] = (o + orig, bl + len(blob))
                M = T - mod.N_FIX
                for tier in tiers(obj):
                    for gi, g in enumerate(tier):
                        ln = g["len"].double().cpu()
                        lis = list(range(gi * a.layer_group, min(L, (gi + 1) * a.layer_group)))
                        for j, li in enumerate(lis):
                            r["Kp"][li] += float(ln[j * 2048: j * 2048 + 1024].sum())
                            r["Vp"][li] += float(ln[j * 2048 + 1024: j * 2048 + 2048].sum())
                        r["hdr"] += nbytes(g) - nbytes(g["data"])
                r["kept"] += keep_counts(mod, obj, L, M)
                for key, val in obj.items():
                    if key in ("bmap", "keep", "tmap", "gmap"):
                        r["mask"] += nbytes(val)
                    elif key == "pgate":
                        r["gate"] += nbytes(val)
                    elif key.startswith("comp_"):
                        r["comp"] += nbytes(val)
                del obj, restored
        print(f"[{i}] {s['task']} T={T}", flush=True)
        del kv, queries
        torch.cuda.empty_cache()
    for tag, _ in cfgs:
        r = acc[tag]
        B = r["blob"]
        Kp, Vp = float(r["Kp"].sum()), float(r["Vp"].sum())
        other = B - Kp - Vp - r["hdr"] - r["mask"] - r["gate"] - r["comp"]
        kept = float(r["kept"].sum())
        print(f"== {tag}: ratio {r['orig'] / B:.1f}x | K payload {100 * Kp / B:.1f}%  V payload {100 * Vp / B:.1f}%  "
              f"headers {100 * r['hdr'] / B:.1f}%  mask {100 * r['mask'] / B:.1f}%  gates {100 * r['gate'] / B:.2f}%  "
              f"comp {100 * r['comp'] / B:.2f}%  container/other {100 * other / B:.2f}%")
        print(f"   bits per kept element: K {8 * Kp / (kept * 128):.3f}  V {8 * Vp / (kept * 128):.3f}  "
              f"| kept {100 * kept / (r['orig'] / (2 * 2 * 128)):.1f}% of entries")
        print(f"   K bytes by layer (% of K): " + " ".join(f"{100 * x / Kp:.0f}" for x in r["Kp"].tolist()))
        print(f"   V bytes by layer (% of V): " + " ".join(f"{100 * x / Vp:.0f}" for x in r["Vp"].tolist()))
        print(f"   ratio by length: " + "  ".join(f"{k} {o / bl:.1f}x ({100 * bl / B:.0f}% of bytes)" for k, (o, bl) in sorted(r["len"].items())))
        print(f"   time: compress mean {sum(r['tc']) / len(r['tc']):.1f}s max {max(r['tc']):.1f}s | decompress mean "
              f"{sum(r['td']) / len(r['td']):.1f}s max {max(r['td']):.1f}s | peak alloc {r['mem']:.1f} GB")


if __name__ == "__main__":
    main()
