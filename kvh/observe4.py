"""Observation 4: per-head attention mass during answer generation (lookahead with full KV).
For each sample, layer, kv-head (4 q-heads pooled): mean over generated steps of attention mass on
  sink (first 4 tokens), mid (context), win (last 64 prompt tokens), gen (tokens generated so far).
Also: number of mid tokens needed to cover 90% / 99% of that head's mid mass (max over steps attention).
Saves runs/observe4.pt; prints head stability across samples.
usage: python -m kvh.observe4 data/dev.jsonl N
"""
import sys, math, torch
from transformers import DynamicCache
from kvh import core
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

data = sys.argv[1] if len(sys.argv) > 1 else "data/dev.jsonl"
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 24
model, tok = core.load_model()
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}


class Dummy:
    query_window = 64


@torch.no_grad()
def run(s):
    ids = core.build_ids(tok, s)
    T = ids.shape[1] - 1
    kv, _, _ = core.prefill(model, Dummy(), ids[:, :-1])
    cache = DynamicCache()
    for li, (k, v) in enumerate(kv):
        cache.update(k, v, li)
    qs = [[] for _ in range(36)]
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def hk(mod, args, kw, li=li):
            hs = kw["hidden_states"]
            cos, sin = kw["position_embeddings"]
            q = mod.q_norm(mod.q_proj(hs).view(*hs.shape[:-1], -1, 128)).transpose(1, 2)
            q, _ = apply_rotary_pos_emb(q, q, cos, sin)
            qs[li].append(q)
        hooks.append(layer.self_attn.register_forward_pre_hook(hk, with_kwargs=True))
    inp, pos = int(ids[0, -1]), T
    try:
        for _ in range(int(s["max_new_tokens"])):
            o = model(input_ids=torch.tensor([[inp]], device="cuda"), position_ids=torch.tensor([[pos]], device="cuda"),
                      cache_position=torch.tensor([pos], device="cuda"), past_key_values=cache, use_cache=True)
            inp, pos = int(o.logits[0, -1].argmax()), pos + 1
            if inp in EOS:
                break
    finally:
        for h in hooks:
            h.remove()
    keys = [l.keys[0] for l in cache.layers]  # [8, T+g, 128]
    g = len(qs[0])
    mass = torch.zeros(36, 8, 4)
    need90 = torch.zeros(36, 8); need99 = torch.zeros(36, 8)
    for li in range(36):
        q = torch.cat(qs[li], 2)[0].float()                        # [32, g, 128]
        k = keys[li][:, :T + g].float()                            # [8, T+g, 128]
        lg = torch.einsum("hqd,htd->hqt", q.reshape(8, 4 * g, 128), k) / math.sqrt(128)
        # causal: step j sees prompt + generated[<=j]
        stepj = torch.arange(g, device="cuda").repeat(4)          # [4g]
        tpos = torch.arange(T + g, device="cuda")
        lg = lg.masked_fill(tpos[None, None, :] > (T + stepj)[None, :, None], float("-inf"))
        a = lg.softmax(-1)                                         # [8, 4g, T+g]
        mass[li, :, 0] = a[:, :, :4].sum(-1).mean(1).cpu()
        mass[li, :, 1] = a[:, :, 4:T - 64].sum(-1).mean(1).cpu()
        mass[li, :, 2] = a[:, :, T - 64:T].sum(-1).mean(1).cpu()
        mass[li, :, 3] = a[:, :, T:].sum(-1).mean(1).cpu()
        mid = a[:, :, 4:T - 64].amax(1)                            # [8, n_mid] max over steps/q-heads
        srt = mid.sort(-1, descending=True).values
        c = srt.cumsum(-1) / srt.sum(-1, keepdim=True)
        need90[li] = (c < 0.90).sum(-1).float().cpu() + 1
        need99[li] = (c < 0.99).sum(-1).float().cpu() + 1
        del lg, a
    return {"task": s["task"], "T": T, "g": g, "mass": mass, "need90": need90, "need99": need99}


res = []
for s in core.load_jsonl(data)[:nmax]:
    r = run(s)
    res.append(r)
    m = r["mass"].mean((0, 1))
    print(f"{r['task']:16s} T={r['T']:6d} g={r['g']:3d} mass sink/mid/win/gen = " + " ".join(f"{x:.2f}" for x in m.tolist()), flush=True)
    torch.cuda.empty_cache()
torch.save(res, "runs/observe4.pt")

M = torch.stack([r["mass"] for r in res])            # [N,36,8,4]
mid = M[..., 1]                                       # [N,36,8]
print("\nmid-mass per layer (mean over samples & heads):", " ".join(f"{x:.2f}" for x in mid.mean((0, 2)).tolist()))
hm = mid.mean(0).flatten()                            # per head mean
print("heads with mean mid-mass <0.05:", int((hm < 0.05).sum()), "<0.10:", int((hm < 0.10).sum()), "of 288")
# stability: correlation of per-head mid mass between random halves of samples
N = mid.shape[0]
a, b = mid[: N // 2].mean(0).flatten(), mid[N // 2:].mean(0).flatten()
print("split-half correlation of per-head mid-mass:", float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
# worst-case: a head 'streaming' on average but high mid mass in some sample
st = hm < 0.05
print("max mid-mass any sample among those heads:", float(mid.reshape(N, -1)[:, st].max()) if st.any() else None)
n90 = torch.stack([r["need90"] for r in res]); n99 = torch.stack([r["need99"] for r in res])
print("mid tokens to cover 90% of mid mass: median", float(n90.median()), "p90", float(n90.flatten().quantile(0.9)))
print("mid tokens to cover 99% of mid mass: median", float(n99.median()), "p90", float(n99.flatten().quantile(0.9)))
print("window mass per layer:", " ".join(f"{x:.2f}" for x in M[..., 2].mean((0, 2)).tolist()))
