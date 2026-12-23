"""Which context would an adaptive entropy coder gain from?  (measurement only, ideal code lengths)
python -m kvh.ctx_probe SUB DATA "i,j,..." ENV...
Captures every coefficient group passed to encode() inside the real compress(): q [Lg*2*1024, N] = (layer, K/V, head, dim) rows
over the kept tokens. Ideal bits (empirical entropy per (row, context) + 3 bytes per extra table) for:
  static      one table per row (what the coder does now, but with an ideal non-parametric table)
  tokC        token energy class (quantile of sum |q| over the 128 dims of the same layer/K-V/head/token, C classes),
              sent as side info (n*log2 C bits per block)
  tokKV       same, one class per (layer, head, token) shared by K and V
  dim8C       causal: class from the energy of dims 0..7 of the same token (no side info; dims 0..7 coded static)
  prevT       causal: min(|q| of the previous kept token in the row, 2)
  prevD       causal: min(|q| of the same token in the previous PCA dim, 2)"""
import math, sys, collections
import torch
from kvh import core
from kvh.sweep import load_mod

sub, data, idx = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
env = dict(kv.split("=", 1) for kv in sys.argv[4:])
model, tok = core.load_model()
mod = load_mod(sub, env)
comp = mod.KVCompressor(model, tok)
rows = []
enc0 = mod.encode
def encode(q, n):
    e = enc0(q, n)
    if q.shape[0] % 1024 == 0:
        rows.append((q.detach().clone(), n.detach().clone(), int(e["len"].long().sum())))
    return e
mod.encode = encode
KC = 12
def hbits(sym, valid, key, nkey):
    """sum over keys of n_k * H_k (bits); sym in [0, 2KC+1], key int [S, N] in [0, nkey) per row-context."""
    S, N = sym.shape
    lin = (torch.arange(S, device=sym.device)[:, None] * nkey + key) * (2 * KC + 2) + sym
    cnt = torch.zeros(S * nkey * (2 * KC + 2), device=sym.device).index_add_(0, lin[valid], torch.ones(int(valid.sum()), device=sym.device))
    cnt = cnt.view(S * nkey, 2 * KC + 2)
    tot = cnt.sum(1, keepdim=True)
    p = cnt / tot.clamp_min(1)
    h = -(cnt * torch.where(cnt > 0, p.log2(), torch.zeros_like(p))).sum()
    ntab = int((tot > 0).sum())
    return float(h), ntab
def quant_class(e, valid, C):
    """e [B, N] energies -> class by within-block quantile among valid tokens."""
    big = torch.where(valid, e, torch.full_like(e, float("inf")))
    rank = big.argsort(1).argsort(1).float()
    nv = valid.sum(1, keepdim=True).clamp_min(1).float()
    return (rank * C / nv).floor().clamp(max=C - 1).long()
allres = collections.defaultdict(lambda: collections.Counter())
for i in idx:
    s = core.load_jsonl(data)[i]
    pre, _ = core.build_parts(tok, s)
    kv, queries, _ = core.prefill(model, comp, pre)
    info = {"input_ids": pre, "context_length": pre.shape[1], "query_window": queries[0].shape[2], "_cache": {}}
    rows.clear()
    with torch.no_grad():
        comp.compress(kv, queries, info)
    struct = getattr(comp, "_struct_n", 0) > 0
    R = collections.Counter()
    for q, n, coded in rows:
        S, N = q.shape
        Lg = S // 2048
        q = q.long().cuda(); n = n.long().cuda()
        valid = torch.arange(N, device="cuda")[None, :] < n[:, None]
        sym = (q.clamp(-KC, KC) + KC)
        sym = torch.where(q.abs() > KC, torch.full_like(sym, 2 * KC + 1), sym)
        R["coded"] += coded * 8
        R["n"] += int(valid.sum())
        h, nt = hbits(sym, valid, torch.zeros_like(sym), 1); R["static"] += h + 24 * nt
        a = q.abs().float() * valid
        blk = a.view(Lg, 2, 8, 128, N)
        vb = valid.view(Lg, 2, 8, 128, N)[:, :, :, 0, :]                          # [Lg,2,8,N]
        for C in (2, 4, 8):
            cls = quant_class(blk.sum(3).reshape(-1, N), vb.reshape(-1, N), C).view(Lg, 2, 8, 1, N).expand(Lg, 2, 8, 128, N).reshape(S, N)
            h, nt = hbits(sym, valid, cls, C)
            R["tok%d" % C] += h + 24 * nt + float(vb.sum()) * math.log2(C)
            e2 = blk.sum(3).sum(1)                                                  # [Lg,8,N] K+V energy
            cls2 = quant_class(e2.reshape(-1, N), vb[:, 0].reshape(-1, N), C).view(Lg, 1, 8, 1, N).expand(Lg, 2, 8, 128, N).reshape(S, N)
            h, nt = hbits(sym, valid, cls2, C)
            R["tokKV%d" % C] += h + 24 * nt + float(vb[:, 0].sum()) * math.log2(C)
            e8 = blk[:, :, :, :8].sum(3)
            cls8 = quant_class(e8.reshape(-1, N), vb.reshape(-1, N), C).view(Lg, 2, 8, 1, N).expand(Lg, 2, 8, 128, N).reshape(S, N)
            first = (torch.arange(S, device="cuda") % 128 < 8)[:, None].expand(S, N)
            h1, nt1 = hbits(sym, valid & first, torch.zeros_like(sym), 1)
            h2, nt2 = hbits(sym, valid & ~first, cls8, C)
            R["dim8_%d" % C] += h1 + h2 + 24 * (nt1 + nt2)
        prevT = torch.cat([torch.zeros(S, 1, dtype=torch.long, device="cuda"), q[:, :-1].abs().clamp(max=2)], 1)
        h, nt = hbits(sym, valid, prevT, 3); R["prevT"] += h + 24 * nt
        qd = q.view(Lg * 2 * 8, 128, N)
        prevD = torch.cat([torch.zeros_like(qd[:, :1]), qd[:, :-1].abs().clamp(max=2)], 1).reshape(S, N)
        h, nt = hbits(sym, valid, prevD, 3); R["prevD"] += h + 24 * nt
    g = "hit" if struct else "miss"
    for k, v in R.items(): allres[g][k] += v
    print("#%d %-16s %s n=%d coded %.0fKB | static %+.1f%% | " % (i, s["task"], g, R["n"], R["coded"] / 8192, 100 * (R["static"] / R["coded"] - 1)) +
          " ".join("%s %+.1f%%" % (k, 100 * (R[k] / R["coded"] - 1)) for k in ("tok2", "tok4", "tok8", "tokKV2", "tokKV4", "tokKV8", "dim8_2", "dim8_4", "dim8_8", "prevT", "prevD")), flush=True)
    del kv, queries; torch.cuda.empty_cache()
for g, R in allres.items():
    print("== %s: payload %.0fKB; vs coded:" % (g, R["coded"] / 8192), " ".join("%s %+.1f%%" % (k, 100 * (R[k] / R["coded"] - 1)) for k in ("static", "tok2", "tok4", "tok8", "tokKV2", "tokKV4", "tokKV8", "dim8_2", "dim8_4", "dim8_8", "prevT", "prevD")))
