"""Where do the bytes go? Lossless-coding diagnostics for subs/v8|v9 (no generation).
Per config, over a few CALIB samples: serialized blob bytes split into payload / per-stream headers / escapes /
position bitmaps, stream counts (constant streams), and the ideal size under (a) per-stream empirical entropy
(what a perfect static model would cost, ignoring table cost) vs the actual rANS payload.
  python -m kvh.size_breakdown --sub subs/v8 --cfg "eq25:KVC_KEEP=0.25 KVC_STEPS=runs/steps_eq.pt" ..."""
import argparse
import io
import math

import torch

from kvh import core
from kvh.sweep import load_mod


def nbytes(o):
    if isinstance(o, torch.Tensor):
        return o.numel() * o.element_size()
    if isinstance(o, dict):
        return sum(nbytes(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(nbytes(v) for v in o)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="subs/v8")
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--cfg", action="append", required=True)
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
        rec = {"ent_bits": 0.0, "nsym": 0, "streams": 0, "const": 0, "empty": 0}
        enc0 = mod.encode

        def enc(q, n, enc0=enc0, rec=rec):
            S, N = q.shape
            valid = torch.arange(N, device=q.device)[None, :] < n.to(q.device)[:, None]
            qq = torch.where(valid, q, torch.zeros_like(q)).long()
            lo = int(qq.min())
            span = int(qq.max()) - lo + 1
            h = torch.zeros(S, span, device=q.device).scatter_add_(1, qq - lo, valid.float())
            cnt = h.sum(1, keepdim=True).clamp_min(1)
            p = h / cnt
            rec["ent_bits"] += float((-(h * torch.log2(p.clamp_min(1e-30)))).sum())
            rec["nsym"] += int(valid.sum())
            rec["streams"] += S
            rec["const"] += int(((h > 0).sum(1) <= 1).sum())
            rec["empty"] += int((n == 0).sum())
            if S % 128:          # kernel warm-up / self-test calls in __init__: not real data
                return enc0(q, n)
            # context classes: per (layer, kind, head) block of 128 PCA-dim rows, token energy sum_d |q| -> C quantile
            # classes (side info). Conditional entropy per (row, class) vs unconditional; count side info + headers.
            C = 4
            B = S // 128
            qb = qq.view(B, 128, N).abs().float()
            vb = valid.view(B, 128, N)[:, 0, :]                                          # [B,N] (same n per block)
            e = (qb.sum(1) + 1e-3 * torch.arange(N, device=q.device)[None]).masked_fill(~vb, float("inf"))
            rank = e.argsort(1).argsort(1).float()                                       # 0..N-1 (invalid last)
            nb = vb.sum(1, keepdim=True).clamp_min(1).float()
            cls = (rank * C / nb).floor().clamp(max=C - 1).long()                        # [B,N]
            cls_rows = cls[:, None, :].expand(B, 128, N).reshape(S, N)
            hc = torch.zeros(S, C, span, device=q.device)
            hc.view(S, -1).scatter_add_(1, cls_rows * span + (qq - lo), valid.float())
            cc = hc.sum(2, keepdim=True).clamp_min(1)
            pc = hc / cc
            rec["ent_ctx_bits"] = rec.get("ent_ctx_bits", 0.0) + float((-(hc * torch.log2(pc.clamp_min(1e-30)))).sum())
            rec["side_bits"] = rec.get("side_bits", 0.0) + float(vb.sum()) * math.log2(C)
            nonconst = ((h > 0).sum(1) > 1)
            rec["extra_hdr_bytes"] = rec.get("extra_hdr_bytes", 0.0) + float(nonconst.sum()) * (C - 1) * 3.0
            return enc0(q, n)

        mod.encode = enc
        comps.append((tag, mod.KVCompressor(model, tok), rec))
    tot = {tag: {"orig": 0, "blob": 0, "payload": 0, "hdr": 0, "esc": 0, "bitmap": 0, "other": 0} for tag, _ in cfgs}
    for i, s in enumerate(core.load_jsonl(a.data)[:a.n]):
        pre, _ = core.build_parts(tok, s)
        T = pre.shape[1]
        with torch.no_grad():
            kv, queries, _ = core.prefill(model, comps[0][1], pre)
            shared = {}
            for tag, comp, rec in comps:
                info = {"input_ids": pre, "context_length": T, "query_window": queries[0].shape[2], "_cache": shared}
                obj = comp.compress(kv, queries, info)
                blob = core.serialize(obj)
                t = tot[tag]
                t["orig"] += sum(k.numel() * k.element_size() * 2 for k, _ in kv)
                t["blob"] += len(blob)
                for key, val in obj.items():
                    if key in ("groups", "groups_lo"):
                        for g in val:
                            t["payload"] += nbytes(g["data"])
                            t["esc"] += nbytes(g["esc"])
                            t["hdr"] += nbytes(g["c"]) + nbytes(g["b"]) + nbytes(g["K"]) + nbytes(g["len"])
                    elif key.startswith("keep"):
                        t["bitmap"] += nbytes(val)
                    else:
                        t["other"] += nbytes(val)
                del obj
        print(f"[{i}] {s['task']} T={T}", flush=True)
        del kv, queries
        torch.cuda.empty_cache()
    for tag, _, rec in comps:
        t = tot[tag]
        B = t["blob"]
        raw = t["payload"] + t["hdr"] + t["esc"] + t["bitmap"] + t["other"]
        ent = rec["ent_bits"] / 8
        print(f"== {tag}: ratio {t['orig'] / B:.1f}  blob {B / 1e6:.2f}MB = payload {100 * t['payload'] / B:.1f}% "
              f"+ headers {100 * t['hdr'] / B:.1f}% + esc {100 * t['esc'] / B:.2f}% + bitmaps {100 * t['bitmap'] / B:.1f}% "
              f"+ other {100 * t['other'] / B:.2f}% + torch.save container {100 * (B - raw) / B:.2f}%")
        print(f"   streams {rec['streams']} (constant {100 * rec['const'] / max(1, rec['streams']):.1f}%, "
              f"empty {rec['empty']}), symbols {rec['nsym']}, bits/symbol actual {8 * t['payload'] / max(1, rec['nsym']):.3f} "
              f"vs empirical-entropy {8 * ent / max(1, rec['nsym']):.3f}  -> model-mismatch overhead "
              f"{100 * (t['payload'] - ent) / B:.1f}% of blob; ratio if headers were free & ideal coding: "
              f"{t['orig'] / (B - t['hdr'] - (t['payload'] - ent)):.1f}")
        if "ent_ctx_bits" in rec:
            ctx = rec["ent_ctx_bits"] / 8
            net = ent - ctx - rec["side_bits"] / 8 - rec["extra_hdr_bytes"]
            print(f"   4-class token-energy context: ideal payload {ent / 1e6:.2f}MB -> {ctx / 1e6:.2f}MB "
                  f"(-{100 * (ent - ctx) / ent:.1f}%), side info {rec['side_bits'] / 8e6:.2f}MB, extra headers "
                  f"{rec['extra_hdr_bytes'] / 1e6:.2f}MB -> NET saving {100 * net / B:.1f}% of blob")


if __name__ == "__main__":
    main()
