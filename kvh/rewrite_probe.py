"""Feasibility: abstractive rewrite of the context (no question), then answer from the rewrite only.
usage: python -m kvh.rewrite_probe DATA TASKS NAME FRACS [CAP]"""
import sys, os, json, time, torch
from kvh import core

data, tasks, name, fracs = sys.argv[1], set(sys.argv[2].split(",")), sys.argv[3], [float(x) for x in sys.argv[4].split(",")]
cap = int(sys.argv[5]) if len(sys.argv) > 5 else 1200
model, tok = core.load_model()
INSTR = ("\n\nRewrite the text above as compact notes that will later be used to answer an unknown question about it. "
         "Cover every document or section. Keep every name, number, date, title and specific fact; drop filler words.")
class Dummy: query_window = 64
pref = tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
pref = pref[:pref.index("X")]
out = open("runs/sweeps/%s_preds.jsonl" % name, "w")
for i, s in enumerate(core.load_jsonl(data)):
    if s["task"] not in tasks:
        continue
    pre_ids, feed = core.build_parts(tok, s)
    T = pre_ids.shape[1]
    tail = tok.apply_chat_template([{"role": "user", "content": "X" + INSTR}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tail = tail[tail.index("X") + 1:]
    ids = torch.cat([pre_ids, tok(tail, return_tensors="pt", add_special_tokens=False).input_ids.cuda()], 1)
    for f in fracs:
        R = min(cap, max(64, int(f * T)))
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=R, do_sample=False, temperature=None, top_p=None, top_k=None)
        torch.cuda.synchronize(); tg = time.time() - t0
        notes = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
        pre2 = tok(pref + notes, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        kv, _, _ = core.prefill(model, Dummy(), pre2)
        ans = core.generate(model, tok, [(k, v) for k, v in kv], pre2.shape[1], feed, int(s["max_new_tokens"]))
        text = tok.decode(ans, skip_special_tokens=True)
        sc = core.score(text, s["answer"], s["task"])
        rec = {"tag": "rw%g" % f, "i": i, "task": s["task"], "T": T, "notes_len": int(pre2.shape[1]), "gen_s": round(tg, 1), "score": sc, "pred": text, "notes": notes[:600]}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print("[rw%g] %3d %-22s T=%5d notes=%4d gen=%5.1fs score=%.2f | %r" % (f, i, s["task"], T, pre2.shape[1], tg, sc, text[:60]), flush=True)
        del kv, g
        torch.cuda.empty_cache()
