"""v56 = v55 + KVC_CTX2=C (C>2): token-energy classes by per-block quantiles (C classes, ceil(log2 C) bit planes of
side info); per group the encoder keeps the smallest of plain / 2-class / C-class coding. C=2 format unchanged."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)


start = s.index("def _ctx2_perm(cls, vb):")
end = s.index("def _esize(e):")
s = s[:start] + '''def _ctxc_rows(q, cls, vb, nb, C):
    S, N = q.shape
    B = S // 128
    qb = q.view(B, 128, N)
    rows, ns = [], []
    for c in range(C):
        o = torch.argsort(torch.where(vb & (cls == c), 0, 1).to(torch.int8), dim=1, stable=True)
        rows.append((o, (vb & (cls == c)).sum(1)))
    return rows


def encode_ctx2(q, n, C=2):
    S, N = q.shape
    B = S // 128
    nb = n.view(B, 128)[:, 0].to(torch.int64)
    vb = torch.arange(N, device=q.device)[None, :] < nb[:, None]
    E = q.abs().view(B, 128, N).sum(1).float()
    Em = torch.where(vb, E, torch.full_like(E, float("nan")))
    cls = torch.zeros(B, N, dtype=torch.int64, device=q.device)
    if C == 2:
        med = torch.nan_to_num(Em.nanmedian(1).values, nan=0.0)
        cls += (E > med[:, None]).long()
    else:
        qs = torch.nan_to_num(torch.nanquantile(Em, torch.linspace(0, 1, C + 1, device=q.device)[1:-1], dim=1), nan=0.0)
        for t in qs:
            cls += (E > t[:, None]).long()
    cls = torch.where(vb, cls, torch.zeros_like(cls))
    qb = q.view(B, 128, N)
    parts, n2 = [], []
    for o, nc in _ctxc_rows(q, cls, vb, nb, C):
        parts.append(qb.gather(2, o[:, None, :].expand(B, 128, N)).reshape(S, N))
        n2.append(nc.repeat_interleave(128))
    e = encode(torch.cat(parts, 0), torch.cat(n2).to(n.dtype))
    nbit = (C - 1).bit_length()
    e["cls"] = _packbits(torch.cat([((cls[vb] >> b) & 1).bool() for b in range(nbit)]))
    if C != 2:
        e["cC"] = torch.tensor([C], dtype=torch.uint8)
    return e


def decode_ctx2(e, n, N):
    S = n.shape[0]
    B = S // 128
    dev = n.device
    C = int(e["cC"][0]) if "cC" in e else 2
    nbit = (C - 1).bit_length()
    nb = n.view(B, 128)[:, 0].to(torch.int64)
    vb = torch.arange(N, device=dev)[None, :] < nb[:, None]
    cls = torch.zeros(B, N, dtype=torch.int64, device=dev)
    tot = int(nb.sum())
    if tot:
        bits = _unpackbits(e["cls"].to(dev), nbit * tot).to(dev).view(nbit, tot).long()
        v = torch.zeros(tot, dtype=torch.int64, device=dev)
        for b in range(nbit):
            v += bits[b] << b
        cls[vb] = v
    rows = _ctxc_rows(torch.zeros(S, N, device=dev), cls, vb, nb, C)
    n2 = torch.cat([nc.repeat_interleave(128) for _, nc in rows]).to(n.dtype)
    q2 = decode(e, n2, N)
    q = torch.zeros(B, 128, N, dtype=q2.dtype, device=dev)
    for c, (o, nc) in enumerate(rows):
        f = q2[c * S:(c + 1) * S].view(B, 128, N).gather(2, torch.argsort(o, 1)[:, None, :].expand(B, 128, N))
        q = torch.where((cls == c)[:, None, :], f, q)
    return torch.where(vb[:, None, :], q, torch.zeros_like(q)).reshape(S, N)


''' + s[end:]

rep("                e2 = encode_ctx2(qg, ng)\n                if _esize(e2) < _esize(eg):\n                    eg = e2\n",
    "                for C_ in ((2,) if CTX2 <= 2 else (2, CTX2)):\n"
    "                    e2 = encode_ctx2(qg, ng, C_)\n"
    "                    if _esize(e2) < _esize(eg):\n"
    "                        eg = e2\n")
open(p, "w").write(s)
print("patched v56")
