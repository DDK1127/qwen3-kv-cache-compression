"""Lossless-change guard: two submissions must reconstruct BIT-IDENTICAL KV caches (only the size may differ).
  python -m kvh.check_identical subsA subsB [n] [ENV=..]   (same env applied to both)"""
import io
import sys

import torch

from kvh import core
from kvh.sweep import load_mod


def main():
    a, b = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 and "=" not in sys.argv[3] else 4
    env = dict(x.split("=", 1) for x in sys.argv[3:] if "=" in x)
    model, tok = core.load_model()
    comps = []
    for sub in (a, b):
        mod = load_mod(sub, env)
        core.seed_all(0)
        comps.append(mod.KVCompressor(model, tok))
    data = core.load_jsonl("data/calib.jsonl")
    data = sorted(data, key=lambda s: s["n_tokens"])
    picks = [data[0], data[len(data) // 2], data[-1]] + data[1:max(1, n - 2)]
    ok = True
    tot = [0, 0]
    for s in picks[:n]:
        pre, _ = core.build_parts(tok, s)
        with torch.no_grad():
            kv, queries, _ = core.prefill(model, comps[0], pre)
            outs = []
            shared = {}
            for j, comp in enumerate(comps):
                info = {"input_ids": pre, "context_length": pre.shape[1], "query_window": queries[0].shape[2],
                        "_cache": shared}
                blob = core.serialize(comp.compress(kv, queries, info))
                tot[j] += len(blob)
                outs.append(comp.decompress(torch.load(io.BytesIO(blob), weights_only=False)))
            same = all(all(torch.equal(x, y) for x, y in zip(la, lb)) for la, lb in zip(outs[0], outs[1]))
            ok &= same
        print(f"T={pre.shape[1]:6d} {s['task']:16s} identical={same}", flush=True)
        del kv, queries, outs
        torch.cuda.empty_cache()
    print(f"RESULT identical={ok}  size {b} / {a} = {tot[1] / tot[0]:.4f}  (ratio gain x{tot[0] / tot[1]:.4f})")


if __name__ == "__main__":
    main()
