"""CPU-only: for every needle item, forced-span fraction nf/M as the struct path computes it (head + needle statements)."""
import sys, json, re, collections
from transformers import AutoTokenizer
sys.argv += []
import importlib.util
spec = importlib.util.spec_from_file_location("c", "subs/v49/compress.py"); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
from kvh import core
rows = []
for f in sys.argv[1:]:
    for s in core.load_jsonl(f):
        if not s["task"].startswith("niah"): continue
        ctx = s["context"].encode()
        keys = list(c._NEEDLE_RE.finditer(ctx))
        n_tok_needles = sum(len(tok(m.group(0).decode(errors="ignore"), add_special_tokens=False).input_ids) for m in keys)
        T = len(tok(s["context"], add_special_tokens=False).input_ids)
        rows.append((s["task"], T, len(keys), (c.STRUCT_HEAD + n_tok_needles) / T, f))
agg = collections.defaultdict(list)
for t, T, nk, fr, f in rows: agg[t].append((fr, T, nk))
for t, v in sorted(agg.items()):
    v.sort()
    print("%-18s n=%3d needles=%s  forced-frac min %.3f med %.3f max %.3f  (max at T=%d)" % (t, len(v), sorted({x[2] for x in v}), v[0][0], v[len(v)//2][0], v[-1][0], v[-1][1]))
