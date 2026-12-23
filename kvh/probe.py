"""Query-agnostic quality probe for a compressed KV (candidate signal for per-sample rate control), and its validation.

Probe: after the context, feed KVzip's "repeat" prompt + a context chunk (teacher-forced) on the full KV and on the
restored KV; KL(full || restored) of the next-token distributions over the chunk tokens, averaged over chunks spread
over the context. Uses only the context (never the question).

Validation: per holdout item, compare the probe of a config with whether that item lost score under the same config
(from an existing HOLDOUT-70 log of the identical compressor), and report how well the probe ranks losing items (AUC).
  python -m kvh.probe --sub subs/v14 --cfg "k20:ENV.." --truth "k20=logs/job_X.log:logtag" ...
"""
import argparse
import io
import json
import re

import torch
from transformers import AttentionInterface, AttentionMaskInterface, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

from kvh import core
from kvh.sweep import load_mod

PROBE_MASKS = {}   # layer -> bool [1, 8, Lc] (per-head visibility of the cached positions)


def probe_attention(module, query, key, value, attention_mask, **kw):
    """cache part: per-head mask (or all visible); new tokens: causal among themselves."""
    q = query.shape[2]
    Lc = key.shape[2] - q
    m = PROBE_MASKS.get(module.layer_idx)
    if m is None:
        m = torch.ones(1, 8, Lc, dtype=torch.bool, device=key.device)
    cm = m.repeat_interleave(module.num_key_value_groups, dim=1)[:, :, None, :].expand(-1, -1, q, -1)
    causal = torch.ones(q, q, dtype=torch.bool, device=key.device).tril()[None, None].expand(1, cm.shape[1], q, q)
    kw.pop("is_causal", None)
    return sdpa_attention_forward(module, query, key, value, torch.cat([cm, causal], -1), is_causal=False, **kw)


AttentionInterface.register("kvh_probe", probe_attention)
AttentionMaskInterface.register("kvh_probe", sdpa_mask)


def probe_logprobs(model, restored, T, chunks):
    """chunks: list of (input ids list, n_target) -> list of log-prob tensors [n_target, V] (predicting the chunk)."""
    old = model.config._attn_implementation
    model.config._attn_implementation = "kvh_probe"
    out = []
    try:
        for ids, nt in chunks:
            PROBE_MASKS.clear()
            cache = DynamicCache()
            for li, item in enumerate(restored):
                cache.update(item[0].to("cuda", torch.bfloat16).contiguous(), item[1].to("cuda", torch.bfloat16).contiguous(), li)
                if len(item) == 3 and item[2] is not None:
                    PROBE_MASKS[li] = item[2].to("cuda", torch.bool)
            pos = torch.arange(T, T + len(ids), device="cuda")
            o = model(input_ids=torch.tensor([ids], device="cuda"), position_ids=pos[None], cache_position=pos,
                      past_key_values=cache, use_cache=True)
            out.append(o.logits[0, -nt - 1:-1].float().log_softmax(-1))
            del cache, o
    finally:
        PROBE_MASKS.clear()
        model.config._attn_implementation = old
    return out


def make_chunks(comp, ids, T, n_chunks, clen):
    N_FIX = comp.prefix_len if hasattr(comp, "prefix_len") else 3
    starts = torch.linspace(N_FIX + 8, T - clen - 1, n_chunks).long().tolist()
    return [(comp.rep_next + ids[s - 8:s] + comp.suffix_ids + ids[s:s + clen], clen) for s in starts]


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="subs/v14")
    ap.add_argument("--data", default="data/holdout.jsonl")
    ap.add_argument("--skip_tasks", default="niah_single_1,vt")
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--truth", action="append", default=[], help="tag=LOG:logtag (per-item results of the same compressor)")
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--clen", type=int, default=32)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default="runs/probe.json")
    a = ap.parse_args()
    cfgs = []
    for c in a.cfg:
        tag, _, rest = c.partition(":")
        cfgs.append((tag, dict(kv.split("=", 1) for kv in rest.split())))
    model, tok = core.load_model()
    comps = []
    for tag, env in cfgs:
        mod = load_mod(a.sub, env)
        core.seed_all(0)
        comps.append((tag, mod.KVCompressor(model, tok)))
    data = core.load_jsonl(a.data)
    idx = [i for i, s in enumerate(data) if s["task"] not in a.skip_tasks.split(",")][:a.n or None]
    res = {tag: {} for tag, _ in cfgs}
    for i in idx:
        s = data[i]
        pre, _ = core.build_parts(tok, s)
        T = pre.shape[1]
        ids = pre[0].tolist()
        with torch.no_grad():
            kv, queries, _ = core.prefill(model, comps[0][1], pre)
            chunks = make_chunks(comps[0][1], ids, T, a.chunks, a.clen)
            ref = probe_logprobs(model, [(k, v) for k, v in kv], T, chunks)
            shared = {}
            for tag, comp in comps:
                info = {"input_ids": pre, "context_length": T, "query_window": queries[0].shape[2], "_cache": shared}
                obj = comp.compress(kv, queries, info)
                blob = core.serialize(obj)
                del obj
                restored = comp.decompress(torch.load(io.BytesIO(blob), weights_only=False))
                lp = probe_logprobs(model, restored, T, chunks)
                kls = [float((r.exp() * (r - l)).sum(-1).mean()) for r, l in zip(ref, lp)]
                res[tag][i] = {"mean": sum(kls) / len(kls), "max": max(kls), "task": s["task"], "T": T}
                del restored, lp
            del kv, queries, ref
            torch.cuda.empty_cache()
        print(f"[{i}] {s['task']:16s} T={T:6d} " + " ".join(f"{t}:{res[t][i]['mean']:.4f}/{res[t][i]['max']:.3f}" for t, _ in cfgs), flush=True)
    json.dump(res, open(a.out, "w"))
    for tr in a.truth:
        tag, _, rest = tr.partition("=")
        log, _, ltag = rest.rpartition(":")
        lost = {}
        for line in open(log):
            m = re.match(r"\[(\S+)\]\s+(\d+)\s+(\S+)\s+ratio=\s*([\d.]+)\s+score=([\d.]+)/([\d.]+)", line)
            if m and m.group(1) == ltag:
                lost[int(m.group(2))] = float(m.group(5)) < float(m.group(6)) - 1e-9
        both = [i for i in res[tag] if i in lost]
        for stat in ("mean", "max"):
            p = [res[tag][i][stat] for i in both if lost[i]]
            n = [res[tag][i][stat] for i in both if not lost[i]]
            print(f"== {tag} vs {ltag}: n={len(both)} lost={len(p)}  AUC({stat}) = {auc(p, n):.3f}  "
                  f"median lost {sorted(p)[len(p) // 2] if p else float('nan'):.4f} vs kept {sorted(n)[len(n) // 2] if n else float('nan'):.4f}")


if __name__ == "__main__":
    main()
