"""Where do the compressed bytes go?  python -m kvh.blob_breakdown SUB DATA N_PER_GROUP ENV...
Per item: share of rANS payload / per-row table params / mask / compensation tokens / torch.save container overhead,
and how much of the non-payload part a generic lossless coder (lzma) would remove."""
import collections, io, json, lzma, sys
import torch
from kvh import core
from kvh.sweep import load_mod

sub, data, nper = sys.argv[1], sys.argv[2], int(sys.argv[3])
env = dict(kv.split("=", 1) for kv in sys.argv[4:])
samples = core.load_jsonl(data)
STRUCT_T = ["niah_multiquery", "niah_single_2", "niah_multivalue", "niah_multikey_1"]
FALL_T = ["qa_2", "cwe", "fwe", "qa_1", "niah_multikey_3"]
picks, seen = [], collections.Counter()
for want in (STRUCT_T, FALL_T):
    got = 0
    for i, s in enumerate(samples):
        if s["task"] in want and seen[s["task"]] == 0 and got < nper:
            picks.append(i); seen[s["task"]] += 1; got += 1
model, tok = core.load_model()
mod = load_mod(sub, env)
comp = mod.KVCompressor(model, tok)
tot = collections.Counter()
for i in picks:
    s = samples[i]
    pre_ids, feed = core.build_parts(tok, s)
    kv, queries, _ = core.prefill(model, comp, pre_ids)
    info = {"input_ids": pre_ids, "context_length": pre_ids.shape[1], "query_window": queries[0].shape[2], "_cache": {}}
    obj = comp.compress(kv, queries, info)
    core.check_hooks(model)
    blob = core.serialize(obj)
    orig = sum(k.numel() * k.element_size() * 2 for k, _ in kv)
    cat, params, ntens = collections.Counter(), [], 0
    def walk(x, key):
        global ntens
        if torch.is_tensor(x):
            ntens += 1
            b = x.numel() * x.element_size()
            cat[key] += b
            if key.startswith("groups.") and key != "groups.data":
                params.append(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, ("groups." + k) if key == "groups" else (key + "." + k if key in ("bmap", "tmap") else k if key == "" else key))
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, key)
    walk(obj, "")
    raw = sum(cat.values())
    cat["container"] = len(blob) - raw
    pb = b"".join(params)
    pl = len(lzma.compress(pb, preset=9 | lzma.PRESET_EXTREME))
    struct = getattr(comp, "_struct_n", 0) > 0
    print("#%d %-16s T=%5d %s ratio=%.1f blob=%.0fKB tensors=%d | %s | params %.0fKB -> lzma %.0fKB" % (
        i, s["task"], pre_ids.shape[1], "STRUCT" if struct else "fallbk", orig / len(blob), len(blob) / 1024, ntens,
        " ".join("%s=%.1f%%" % (k, 100 * v / len(blob)) for k, v in sorted(cat.items(), key=lambda kv: -kv[1])),
        len(pb) / 1024, pl / 1024), flush=True)
    g = "S" if struct else "F"
    tot[g + "blob"] += len(blob); tot[g + "par"] += len(pb); tot[g + "parl"] += pl; tot[g + "cont"] += cat["container"]
    tot[g + "comp"] += cat["comp_k"] + cat["comp_v"]; tot[g + "mask"] += sum(v for k, v in cat.items() if k.startswith(("bmap", "keep", "tmap")))
    del kv, queries, obj
    torch.cuda.empty_cache()
for g, nm in (("S", "struct"), ("F", "fallback")):
    if tot[g + "blob"]:
        b = tot[g + "blob"]
        print("== %s: table params %.1f%% (lzma saves %.1f%% of blob) | container %.1f%% | comp tokens %.1f%% | mask %.1f%%" % (
            nm, 100 * tot[g + "par"] / b, 100 * (tot[g + "par"] - tot[g + "parl"]) / b, 100 * tot[g + "cont"] / b,
            100 * tot[g + "comp"] / b, 100 * tot[g + "mask"] / b))
