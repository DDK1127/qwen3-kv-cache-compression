"""Can a generic "what matters" probe tell needle-in-haystack contexts from dense documents? (measurement only)

For each sample: prefill the context, then feed a fixed generic instruction + let the model answer greedily for a few
tokens; record, per (layer, kv-head, context token), the max attention the probe/answer tokens give it (KVzip-style
max). Per-token score = mean over layers of max over heads. Reports per task:
  conc80  : fraction of context tokens holding 80% of the per-token score mass (small = concentrated)
  rec@k   : share of RULER statement tokens (needle / VAR lines, located by regex FOR EVALUATION ONLY) inside the
            top-k% tokens
for each probe and for the cached KVzip scores (runs/zcache) as reference. Nothing here is used by a compressor.
  python -m kvh.probe_conc --data data/dev.jsonl
"""
import argparse
import collections
import hashlib
import os
import re

import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from kvh import core

N_FIX = 3
PROBES = {
    "facts": "\n\nWhat are the most important facts in the text above? List them briefly.",
    "summ": "\n\nSummarize the text above in a few sentences.",
}
STMT = [re.compile(r"One of the special magic [a-z]+ for [^\n]{1,200}? is: [^\n]{1,100}?\."),
        re.compile(r"VAR [A-Z]+ = (?:VAR [A-Z]+|[0-9]+)")]


def conc(x, mass=0.8):
    v, _ = x.sort(descending=True)
    c = v.cumsum(0) / v.sum().clamp_min(1e-12)
    return float((c < mass).float().mean())


def recall(x, mask, frac):
    k = max(1, int(round(frac * x.numel())))
    top = torch.zeros_like(mask)
    top[x.topk(k).indices] = True
    return float((top & mask).sum() / mask.sum().clamp_min(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dev.jsonl")
    ap.add_argument("--gen", type=int, default=48)
    a = ap.parse_args()
    model, tok = core.load_model()
    L = model.config.num_hidden_layers
    text = tok.apply_chat_template([{"role": "user", "content": "@@@@"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    suffix = tok(text.split("@@@@")[1], add_special_tokens=False).input_ids
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    state = {}

    def make_hook(li):
        def hk(mod, args, kw):
            if not state.get("on"):
                return
            hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
            cos, sin = kw["position_embeddings"]
            shp = (*hs.shape[:-1], -1, 128)
            q = mod.q_norm(mod.q_proj(hs).view(shp)).transpose(1, 2)
            kn = mod.k_norm(mod.k_proj(hs).view(shp)).transpose(1, 2)
            q, kn = apply_rotary_pos_emb(q, kn, cos, sin)
            kc = state["cache"].layers[li].keys[0]                                      # [8, Tc, 128]
            ks = torch.cat([kc, kn[0]], 1).float()
            n, Tc, T = q.shape[2], kc.shape[1], state["T"]
            lg = torch.einsum("hgqd,htd->hgqt", q[0].reshape(8, 4, n, 128).float(), ks) / 128 ** 0.5
            qi = torch.arange(n, device="cuda")[:, None]
            kj = torch.arange(n, device="cuda")[None, :]
            lg[..., Tc:] = lg[..., Tc:].masked_fill(kj > qi, float("-inf"))
            att = lg.softmax(-1)[..., N_FIX:T]                                           # context only
            s = state["S"]
            s[li] = torch.maximum(s[li], att.amax(dim=(1, 2)))
        return hk

    hooks = [layer.self_attn.register_forward_pre_hook(make_hook(li), with_kwargs=True)
             for li, layer in enumerate(model.model.layers)]
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    try:
        for s in core.load_jsonl(a.data):
            pre, _ = core.build_parts(tok, s)
            T = pre.shape[1]
            M = T - N_FIX
            content = s["context"].rstrip()
            full = tok.apply_chat_template([{"role": "user", "content": content + "\n\n" + s["question"].strip()}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ctx_text = full[: full.index(content) + len(content)]
            enc = tok(ctx_text, add_special_tokens=False, return_offsets_mapping=True)
            assert len(enc.input_ids) == T
            spans = [m.span() for p in STMT for m in p.finditer(ctx_text)]
            mask = torch.zeros(M, dtype=torch.bool, device="cuda")
            for i, (o0, o1) in enumerate(enc.offset_mapping[N_FIX:]):
                if any(o0 < b and o1 > a_ for a_, b in spans):
                    mask[i] = True
            per = {}
            zp = "runs/zcache/%s_%d.pt" % (hashlib.sha1(pre.cpu().numpy().tobytes()).hexdigest(), 2048)
            if os.path.exists(zp):
                z = torch.load(zp, map_location="cuda").float()[:, :, N_FIX:]
                per["kvzip"] = z.amax(1).mean(0)
            with torch.no_grad():
                state["on"] = False
                cache = DynamicCache()
                state["cache"], state["T"] = cache, T
                state["S"] = torch.zeros(L, 8, M, device="cuda")
                model(input_ids=pre, past_key_values=cache, use_cache=True, logits_to_keep=1)   # hooks off
                state["on"] = True
                for name, ptxt in PROBES.items():
                    cache.crop(T)
                    state["S"] = torch.zeros(L, 8, M, device="cuda")
                    ids = tok(ptxt, add_special_tokens=False).input_ids + suffix
                    pos = torch.arange(T, T + len(ids), device="cuda")
                    out = model(input_ids=torch.tensor([ids], device="cuda"), position_ids=pos[None], cache_position=pos,
                                past_key_values=cache, use_cache=True, logits_to_keep=1)
                    p = T + len(ids)
                    for _ in range(a.gen):
                        t = int(out.logits[0, -1].argmax())
                        if t == eos:
                            break
                        pp = torch.tensor([p], device="cuda")
                        out = model(input_ids=torch.tensor([[t]], device="cuda"), position_ids=pp[None], cache_position=pp,
                                    past_key_values=cache, use_cache=True, logits_to_keep=1)
                        p += 1
                    per[name] = state["S"].amax(1).mean(0)
                del cache
            for name, x in per.items():
                st = stats[s["task"]]
                st[name + ":conc80"].append(conc(x))
                if mask.any():
                    for f in (0.01, 0.03, 0.05):
                        st[name + ":rec@%d" % round(100 * f)].append(recall(x, mask, f))
            torch.cuda.empty_cache()
            print("done", s["task"], T, flush=True)
    finally:
        for h in hooks:
            h.remove()
    keys = sorted({k for st in stats.values() for k in st})
    for name in ["kvzip"] + list(PROBES):
        cols = [k for k in keys if k.startswith(name + ":")]
        print("\n== %s  (%s)" % (name, "  ".join(c.split(":")[1] for c in cols)))
        for t, st in sorted(stats.items(), key=lambda kv: sum(kv[1].get(name + ":conc80", [1])) / max(1, len(kv[1].get(name + ":conc80", [1])))):
            vals = ["%6.3f" % (sum(st[c]) / len(st[c])) if st.get(c) else "     -" for c in cols]
            print("  %-16s n=%d  %s" % (t, len(st.get(name + ":conc80", [])), "  ".join(vals)))


if __name__ == "__main__":
    main()
