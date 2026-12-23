"""Extractive text deletion by surprisal (Selective-Context style): drop the most predictable context tokens,
protecting digits, capitalised words and line breaks. usage: python -m kvh.make_qadel SRC.jsonl TASKS OUT_PREFIX FRACS"""
import sys, json, torch
from kvh import core
src, tasks, outp, fracs = sys.argv[1], set(sys.argv[2].split(",")), sys.argv[3], [float(x) for x in sys.argv[4].split(",")]
model, tok = core.load_model()
outs = {f: [] for f in fracs}; ratio = {f: [] for f in fracs}
for s in core.load_jsonl(src):
    if s["task"] not in tasks: continue
    ctx_ids = tok(s["context"], add_special_tokens=False).input_ids
    pre = tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    pre_ids = tok(pre[:pre.index("X")], add_special_tokens=False).input_ids
    ids = torch.tensor([pre_ids + ctx_ids], device="cuda")
    with torch.no_grad():
        h = model.model(input_ids=ids).last_hidden_state[0]
        lp = torch.empty(ids.shape[1] - 1, device="cuda")
        for a in range(0, ids.shape[1] - 1, 2048):
            lg = model.lm_head(h[a:a + 2048]).float().log_softmax(-1)
            b = min(a + 2048, ids.shape[1] - 1)
            lp[a:b] = lg[: b - a].gather(1, ids[0, a + 1:b + 1, None])[:, 0]
    sur = (-lp[len(pre_ids) - 1:]).tolist()            # surprisal of each context token
    toks = [tok.decode([t]) for t in ctx_ids]
    prot = [any(c.isdigit() for c in w) or w.strip()[:1].isupper() or "\n" in w or i < 48 for i, w in enumerate(toks)]
    cand = sorted((x, i) for i, x in enumerate(sur) if not prot[i])
    for f in fracs:
        drop = {i for _, i in cand[: int(f * len(ctx_ids))]}
        new_ids = [t for i, t in enumerate(ctx_ids) if i not in drop]
        outs[f].append(dict(s, context=tok.decode(new_ids)))
        ratio[f].append(len(new_ids) / len(ctx_ids))
    del h, lp; torch.cuda.empty_cache()
for f in fracs:
    with open("%s%d.jsonl" % (outp, int(f * 100)), "w") as fo:
        for o in outs[f]: fo.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("frac %.2f: %d items, kept tokens x%.2f" % (f, len(outs[f]), sum(ratio[f]) / len(ratio[f])))
print(outs[fracs[-1]][0]["context"][200:700])
