"""Local retention check: restored KV entries / (layers*8*T) per item, vs keep + cf*(1-keep)."""
import sys, io, torch
from kvh import core
from kvh.sweep import load_mod
sub, data, tasks, env = sys.argv[1], sys.argv[2], set(sys.argv[3].split(",")), dict(kv.split("=", 1) for kv in sys.argv[4:])
mod = load_mod(sub, env)
model, tok = core.load_model()
comp = mod.KVCompressor(model, tok)
seen = set()
for i, s in enumerate(core.load_jsonl(data)):
    if s["task"] not in tasks or s["task"] in seen: continue
    seen.add(s["task"])
    pre_ids, feed = core.build_parts(tok, s)
    kv, q, _ = core.prefill(model, comp, pre_ids)
    info = {"input_ids": pre_ids, "context_length": pre_ids.shape[1], "query_window": q[0].shape[2], "_cache": {}}
    obj = comp.compress(kv, q, info)
    blob = core.serialize(obj)
    res = comp.decompress(torch.load(io.BytesIO(blob), weights_only=False))
    T = pre_ids.shape[1]; tot = 0; desc = []
    for layer in res:
        ts = [x for x in layer if torch.is_tensor(x)]
        k = ts[0]; m = [x for x in ts[2:] if x.dim() == 3 and x.shape[1] == 8]
        tot += float(m[0].float().sum()) if m else k.shape[1] * k.shape[2]
        if not desc: desc = [tuple(x.shape) for x in ts]
    print("%3d %-22s T=%5d retention=%.4f code=%s shapes=%s" % (i, s["task"], T, tot / (len(res) * 8 * T), getattr(comp, "_probe_code", None), desc), flush=True)
    del kv, q, obj, res; torch.cuda.empty_cache()
