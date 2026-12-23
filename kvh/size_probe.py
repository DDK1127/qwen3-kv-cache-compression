"""Byte breakdown of one compressed item per task: rANS payload vs lzma-coded tables (per key)."""
import sys, os, lzma, json, collections
import torch
from kvh import core
from kvh.sweep import load_mod

sub, data, env = sys.argv[1], sys.argv[2], dict(kv.split("=", 1) for kv in sys.argv[3:])
mod = load_mod(sub, env)
model, tok = core.load_model()
comp = mod.KVCompressor(model, tok)
seen = collections.Counter()
for i, s in enumerate(core.load_jsonl(data)):
    if seen[s["task"]] >= 1:
        continue
    seen[s["task"]] += 1
    pre_ids, feed = core.build_parts(tok, s)
    kv, queries, _ = core.prefill(model, comp, pre_ids)
    info = {"input_ids": pre_ids, "context_length": pre_ids.shape[1], "query_window": queries[0].shape[2], "_cache": {}}
    obj = comp.compress(kv, queries, info)
    orig = sum(k.numel() * k.element_size() * 2 for k, _ in kv)
    pk = obj["pk"] if isinstance(obj, dict) and "pk" in obj else None
    if pk is None:
        print(i, s["task"], "not packed"); continue
    blob = pk.cpu().numpy().tobytes()
    n = int.from_bytes(blob[:8], "little")
    c = mod._unpack(pk)
    rows = []
    def walk(x, key):
        if torch.is_tensor(x):
            b = x.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes() if x.numel() else b""
            raw = key in mod._PAYLOAD_KEYS
            rows.append((key, raw, len(b), len(b) if raw else len(lzma.compress(b, preset=9))))
        elif isinstance(x, dict):
            for k, v in x.items(): walk(v, k if key is None else key)
        elif isinstance(x, (list, tuple)):
            for v in x: walk(v, key)
    walk(c, None)
    agg = collections.defaultdict(lambda: [0, 0, 0])
    for k, raw, nb, lz in rows:
        a = agg[(k, raw)]; a[0] += 1; a[1] += nb; a[2] += lz
    T = pre_ids.shape[1]
    print("== %3d %-16s T=%5d total=%8d B (ratio %.0fx)  payload=%d  tables(lzma)=%d (%.1f%%)" % (i, s["task"], T, len(blob), orig / len(blob), len(blob) - 8 - n, n, 100 * n / len(blob)), flush=True)
    for (k, raw), (cnt, nb, lz) in sorted(agg.items(), key=lambda kv: -kv[1][2])[:8]:
        print("     %-10s %s n=%4d raw=%8d  sep-lzma=%8d" % (k, "PAY" if raw else "tab", cnt, nb, lz), flush=True)
    del kv, queries, obj
    torch.cuda.empty_cache()
