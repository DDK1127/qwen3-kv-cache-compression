"""Per-context query-agnostic features that might predict how much compression a context tolerates (measurement only).

Literature: Compactor (Chari & Van Durme, arXiv 2507.08143) predicts the max retention a context supports from the
context's own mean NLL (b = a*NLL(c) + b0) and scores tokens with attention + approximate leverage scores of pre-RoPE
keys. Here we compute, per sample, on the compress-time prefill (context only, no question):
  nll        mean NLL of context tokens (Compactor's statistic)
  nll_top5   share of total NLL carried by the 5% most surprising tokens (surprisal concentration)
  hi6        fraction of tokens with NLL > 6 nats
  gz         gzip ratio of the context text (compressed bytes / raw bytes; low = repetitive)
  lev_hi     mean over (layer, kv-head) of the fraction of tokens whose pre-RoPE key leverage > 8x the average
  lev_top5   mean share of leverage mass in the top 5% tokens
and, FOR EVALUATION ONLY (regex on RULER statements, never used by a compressor), the recall of statement tokens
inside the top-3% tokens by NLL and by leverage.
  python -m kvh.ctx_feats data/dev.jsonl runs/feats_dev.jsonl
"""
import gzip
import json
import re
import sys

import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from kvh import core

N_FIX = 3
STMT = [re.compile(r"One of the special magic [a-z]+ for [^\n]{1,200}? is: [^\n]{1,100}?\."),
        re.compile(r"VAR [A-Z]+ = (?:VAR [A-Z]+|[0-9]+)")]


def topk_recall(x, mask, frac=0.03):
    if not mask.any():
        return None
    k = max(1, int(round(frac * x.numel())))
    top = torch.zeros_like(mask)
    top[x.topk(k).indices] = True
    return float((top & mask).sum() / mask.sum())


def main():
    src, dst = sys.argv[1], sys.argv[2]
    model, tok = core.load_model()
    out = open(dst, "w")
    for idx, s in enumerate(core.load_jsonl(src)):
        pre, _ = core.build_parts(tok, s)
        T = pre.shape[1]
        content = s["context"].rstrip()
        full = tok.apply_chat_template([{"role": "user", "content": content + "\n\n" + s["question"].strip()}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ctx_text = full[: full.index(content) + len(content)]
        enc = tok(ctx_text, add_special_tokens=False, return_offsets_mapping=True)
        assert len(enc.input_ids) == T
        spans = [m.span() for p in STMT for m in p.finditer(ctx_text)]
        off = torch.tensor(enc.offset_mapping[N_FIX:], device="cuda")
        mask = torch.zeros(off.shape[0], dtype=torch.bool, device="cuda")
        if spans:
            sp = torch.tensor(spans, device="cuda")
            for c0 in range(0, sp.shape[0], 512):
                c = sp[c0:c0 + 512]
                mask |= ((off[:, :1] < c[None, :, 1]) & (off[:, 1:] > c[None, :, 0])).any(1)
        with torch.no_grad():
            cache = DynamicCache()
            h = model.model(input_ids=pre, past_key_values=cache, use_cache=True).last_hidden_state[0]
            nll = torch.empty(T - 1, device="cuda")
            for c0 in range(0, T - 1, 1024):
                c1 = min(T - 1, c0 + 1024)
                lp = model.lm_head(h[c0:c1]).float().log_softmax(-1)
                nll[c0:c1] = -lp.gather(1, pre[0, c0 + 1:c1 + 1, None]).squeeze(1)
                del lp
            del h
            # nll[j] is the surprisal of token j+1; context tokens are N_FIX..T-1
            tn = nll[N_FIX - 1:]                                                   # [M]
            M = tn.numel()
            srt = tn.sort(descending=True).values
            pos = torch.arange(T, device="cuda")[None]
            cos, sin = model.model.rotary_emb(torch.zeros(1, device="cuda", dtype=torch.float32), pos)
            cos, sin = cos[0, N_FIX:].float(), sin[0, N_FIX:].float()
            lev_hi, lev_top5, lev_score = [], [], torch.zeros(M, device="cuda")
            for li in range(len(cache.layers)):
                k = cache.layers[li].keys[0, :, N_FIX:].float()                    # [8, M, 128] post-RoPE
                k = k * cos - rotate_half(k) * sin                                 # undo RoPE
                for hh in range(k.shape[0]):
                    q, _ = torch.linalg.qr(k[hh])                                  # leverage = row norms of Q
                    lev = (q * q).sum(1)
                    lev_hi.append(float((lev > 8 * lev.mean()).float().mean()))
                    ls = lev.sort(descending=True).values
                    lev_top5.append(float(ls[: max(1, M // 20)].sum() / ls.sum()))
                    lev_score += lev / lev.sum()
            del cache
        raw = ctx_text.encode()
        rec = {
            "i": idx, "task": s["task"], "n_tokens": T,
            "nll": float(tn.mean()),
            "nll_top5": float(srt[: max(1, M // 20)].sum() / srt.sum()),
            "hi6": float((tn > 6).float().mean()),
            "gz": len(gzip.compress(raw, 6)) / len(raw),
            "lev_hi": sum(lev_hi) / len(lev_hi),
            "lev_top5": sum(lev_top5) / len(lev_top5),
            "eval_stmt_frac": float(mask.float().mean()),
            "eval_rec3_nll": topk_recall(tn, mask),
            "eval_rec3_lev": topk_recall(lev_score, mask),
        }
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print("done", idx, s["task"], T, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float)}, flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
