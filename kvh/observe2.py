"""Observation 2: compare importance scores by answer-token recall.
Scores per layer l, kv-head h, context token t:
  win   : prefill attention of last-W queries (mean over W, max over 4 q-heads)
  look  : attention of G greedily generated tokens (full KV) (max over steps & 4 q-heads)
  both  : max(win_norm, look_norm)
Selection variants:
  tok   : top-K tokens (maxpool 7)
  chunkC: top-(K/C) chunks of C contiguous tokens (chunk score = max)
Recall per answer string = best occurrence coverage; averaged over answers. 'full' = all answers fully kept.
Reported: per-layer own selection (mean over layers 8..35) and shared selection (sum of layers 14..24).
usage: python -m kvh.observe2 data/dev.jsonl N G
"""
import sys, math, torch
import torch.nn.functional as F
from transformers import DynamicCache
from kvh import core

data = sys.argv[1] if len(sys.argv) > 1 else "data/dev.jsonl"
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 999
G = int(sys.argv[3]) if len(sys.argv) > 3 else 48
Ks = (64, 128, 256, 512, 1024)
CH = (1, 16, 32, 64)
SH_LAYERS = list(range(14, 25))
model, tok = core.load_model()
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}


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


@torch.no_grad()
def lookahead(cache, first, T, steps):
    qs = [[] for _ in range(36)]
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def hk(mod, args, kw, li=li):
            hs = kw["hidden_states"]
            cos, sin = kw["position_embeddings"]
            q = mod.q_norm(mod.q_proj(hs).view(*hs.shape[:-1], -1, 128)).transpose(1, 2)
            q, _ = core.apply_rotary_pos_emb(q, q, cos, sin)
            qs[li].append(q)
        hooks.append(layer.self_attn.register_forward_pre_hook(hk, with_kwargs=True))
    inp, pos, gen = first, T, []
    try:
        for _ in range(steps):
            o = model(input_ids=torch.tensor([[inp]], device="cuda"), position_ids=torch.tensor([[pos]], device="cuda"),
                      cache_position=torch.tensor([pos], device="cuda"), past_key_values=cache, use_cache=True)
            inp = int(o.logits[0, -1].argmax()); pos += 1
            if inp in EOS:
                break
            gen.append(inp)
    finally:
        for h in hooks:
            h.remove()
    return [torch.cat(q, 2) for q in qs], gen


def attn(q, k):  # q [32,n,128], k [8,T,128] -> [8, 4n, T]
    return (torch.einsum("hqd,htd->hqt", q.reshape(8, -1, 128).float(), k.float()) / math.sqrt(128)).softmax(-1)


def select(score, K, C):  # score [T] -> bool keep mask
    T = score.shape[0]
    if C == 1:
        s = F.max_pool1d(score[None, None], 7, 1, 3)[0, 0]
        keep = torch.zeros(T, dtype=torch.bool, device=score.device)
        keep[s.topk(min(K, T)).indices] = True
        return keep
    pad = (-T) % C
    s = F.pad(score, (0, pad), value=-1).view(-1, C).max(1).values
    nck = max(1, K // C)
    keep = torch.zeros(s.shape[0], dtype=torch.bool, device=score.device)
    keep[s.topk(min(nck, s.shape[0])).indices] = True
    return keep.repeat_interleave(C)[:T]


def recall(keep, ans_spans):
    vals = []
    for spans in ans_spans:
        vals.append(max(keep[torch.tensor(sp, device=keep.device)].float().mean().item() for sp in spans))
    return sum(vals) / len(vals), float(all(v >= 0.999 for v in vals))


samples = core.load_jsonl(data)[:nmax]
methods = ("win", "look", "both")
acc = {}  # (method, C, K, mode) -> list of (recall, full)
for si, s in enumerate(samples):
    if s["task"] in ("cwe", "fwe"):
        continue
    ids = core.build_ids(tok, s)[:, :-1]
    T = ids.shape[1]
    toks = ids[0].tolist()
    ctx_end = T - 80
    ans_spans = []
    for a in s["answer"]:
        sp = [x for x in find_spans(toks, a) if x[0] < ctx_end]
        if sp:
            ans_spans.append(sp)
    if not ans_spans:
        continue
    kv, queries, logits = core.prefill(model, Dummy(), ids)
    ks = [k[0].clone() for k, _ in kv]
    cache = DynamicCache()
    for li, (k, v) in enumerate(kv):
        cache.update(k, v, li)
    lq, gen = lookahead(cache, int(core.build_ids(tok, s)[0, -1]), T, min(G, int(s["max_new_tokens"])))
    del cache, kv
    sc = {m: [] for m in methods}
    for li in range(36):
        w = attn(queries[li][0], ks[li]).mean(1)              # [8, T] mean over (4 heads x W)  (coarse)
        lk = attn(lq[li][0], ks[li][:, :T]).max(1).values    # [8, T]
        w = w.max(0).values; lk = lk.max(0).values           # max over kv heads -> layer-level score
        w[ctx_end:] = 0; lk[ctx_end:] = 0
        sc["win"].append(w / w.max()); sc["look"].append(lk / lk.max())
        sc["both"].append(torch.maximum(sc["win"][-1], sc["look"][-1]))
    for m in methods:
        shared = torch.stack([sc[m][l] for l in SH_LAYERS]).sum(0)
        for C in CH:
            for K in Ks:
                r = [recall(select(sc[m][l], K, C), ans_spans) for l in range(8, 36)]
                acc.setdefault((m, C, K, "layer"), []).append((sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r)))
                acc.setdefault((m, C, K, "shared"), []).append(recall(select(shared, K, C), ans_spans))
    print(f"{si:3d} {s['task']:16s} T={T:6d} gen={tok.decode(gen)[:60]!r}", flush=True)
    del queries, lq, ks
    torch.cuda.empty_cache()

print("\nmethod chunk mode   | " + " ".join(f"K={K:<5d}rec/full" for K in Ks))
for m in methods:
    for C in CH:
        for mode in ("layer", "shared"):
            row = []
            for K in Ks:
                v = acc[(m, C, K, mode)]
                row.append(f"{sum(x[0] for x in v)/len(v):.2f}/{sum(x[1] for x in v)/len(v):.2f}    ")
            print(f"{m:5s} C={C:<3d} {mode:6s} | " + " ".join(row))
print("n samples:", len(acc[("win", 1, 64, "layer")]))
