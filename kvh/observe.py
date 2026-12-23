"""Observation: which layer's attention (from the question window) ranks the answer tokens highest?
For each sample with locatable answer tokens and each layer, compute recall@K of answer tokens under:
  win  : softmax attention of last-W queries, mean over (4 q-heads, W), max over 8 kv-heads, maxpool 7
  last : same but only the last query token
Saves per-sample per-layer recall arrays to runs/observe.pt and prints a summary.
usage: python -m kvh.observe [data] [n]
"""
import sys, math, torch
import torch.nn.functional as F
from kvh import core

data = sys.argv[1] if len(sys.argv) > 1 else "data/dev.jsonl"
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 999
Ks = (32, 64, 128, 256, 512, 1024)
samples = core.load_jsonl(data)[:nmax]
model, tok = core.load_model()


class Dummy:
    query_window = 64


def find_spans(toks, ans):
    out = []
    for pre in ("", " ", "\n"):
        a = tok(pre + ans, add_special_tokens=False).input_ids
        if pre and a and a[0] in tok(pre, add_special_tokens=False).input_ids:
            a = a[1:]
        n = len(a)
        out += [list(range(p, p + n)) for p in range(len(toks) - n) if toks[p:p + n] == a]
        if out:
            break
    return out


res = []
for si, s in enumerate(samples):
    if s["task"] in ("cwe", "fwe"):
        continue
    ids = core.build_ids(tok, s)[:, :-1]
    T = ids.shape[1]
    toks = ids[0].tolist()
    ctx_end = T - 80  # exclude question region (question repeats keys, not values)
    need = set()
    for a in s["answer"]:
        for sp in find_spans(toks, a):
            if sp[0] < ctx_end:
                need.update(sp)
    if not need:
        print("skip (answer not found)", si, s["task"]); continue
    need = torch.tensor(sorted(need), device="cuda")
    kv, queries, _ = core.prefill(model, Dummy(), ids)
    rec = {"win": torch.zeros(36, len(Ks)), "last": torch.zeros(36, len(Ks)), "rank_win": torch.zeros(36)}
    for li, (k, v) in enumerate(kv):
        q = queries[li][0].reshape(8, -1, 128).float()   # [8, 4W, 128]
        att = (torch.einsum("hqd,htd->hqt", q, k[0].float()) / math.sqrt(128)).softmax(-1)
        for mode in ("win", "last"):
            a = att.mean(1) if mode == "win" else att.view(8, 4, -1, T)[:, :, -1].mean(1)
            a = a.max(0).values
            a = F.max_pool1d(a[None, None], 7, 1, 3)[0, 0]
            a[ctx_end:] = -1  # rank only context tokens
            order = a.argsort(descending=True)
            rank = torch.empty_like(order); rank[order] = torch.arange(T, device="cuda")
            r = rank[need]
            for j, K in enumerate(Ks):
                rec[mode][li, j] = (r < K).float().mean()
            if mode == "win":
                rec["rank_win"][li] = r.float().max()
        del att
    res.append({"i": si, "task": s["task"], "T": T, "n_need": len(need), **rec})
    best = rec["win"][:, Ks.index(128)]
    print(f"{si:3d} {s['task']:16s} T={T:6d} need={len(need):3d} | recall@128 per layer (win): "
          + "".join("#" if x >= 0.999 else ("+" if x >= 0.5 else ".") for x in best.tolist()), flush=True)
    del kv, queries
    torch.cuda.empty_cache()

torch.save(res, "runs/observe.pt")
W = torch.stack([r["win"] for r in res]); L = torch.stack([r["last"] for r in res])
print("\nmean recall over samples (rows=layer, cols=K", Ks, ")")
for li in range(36):
    print(f"L{li:2d} win " + " ".join(f"{x:.2f}" for x in W[:, li].mean(0).tolist())
          + " | last " + " ".join(f"{x:.2f}" for x in L[:, li].mean(0).tolist())
          + f" | full@128 {(W[:, li, 2] >= 0.999).float().mean():.2f}")
# best single layer and best union of layers (sum of normalized scores not computed here)
