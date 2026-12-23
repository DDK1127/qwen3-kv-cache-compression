"""Uncompressed reference (= official template behaviour) without writing multi-GB blobs.
usage: python -m kvh.make_ref data/dev.jsonl runs/ref_dev
"""
import json, os, sys, torch
from kvh import core

data, out = sys.argv[1], sys.argv[2]
model, tok = core.load_model()


class Dummy:
    query_window = 64


os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "preds.jsonl"), "w") as f:
    for i, s in enumerate(core.load_jsonl(data)):
        pre, feed = core.build_parts(tok, s)
        kv, _, _ = core.prefill(model, Dummy(), pre)
        gen = core.generate(model, tok, [(k.clone(), v.clone()) for k, v in kv], pre.shape[1], feed,
                            int(s["max_new_tokens"]))
        text = tok.decode(gen, skip_special_tokens=True)
        sc = core.score(text, s["answer"], s["task"])
        f.write(json.dumps({"i": i, "task": s["task"], "pred": text, "score": sc}, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{i:3d} {s['task']:16s} score={sc:.2f} | {text[:60]!r}", flush=True)
        del kv
        torch.cuda.empty_cache()
