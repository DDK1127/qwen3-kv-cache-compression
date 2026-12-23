"""How many bits could context modelling save on the tier symbol streams? (lossless; compares pooled entropies)"""
import glob, sys, torch, math
torch.set_num_threads(16)
A = 32; NS = 2 * A + 2                      # symbols -A..A, + escape bin
NCLS = 32 * 16
def H(counts):                             # total code length (bits) of a [*, NS] count table, ideal static per row of table
    c = counts.double(); tot = c.sum(-1, keepdim=True)
    p = c / tot.clamp_min(1)
    return float(-(c * torch.where(c > 0, p.log2(), torch.zeros_like(p))).sum())
def bucket(e, edges):
    return torch.bucketize(e, torch.tensor(edges))
acc = {}
nsym = 0; rowbits = 0.0; esc = 0
files = sorted(glob.glob(sys.argv[1] + "/*.pt"))
for f in files:
    d = torch.load(f); q, n = d["q"].long(), d["n"].long()
    S, N = q.shape
    if S % 2048 or N == 0: continue
    esc += d["esc"]
    nb = S // 1024
    q = q.view(nb, 8, 128, N); n = n.view(nb, 8, 128)[:, :, 0]               # same token count for all dims of a head
    valid = (torch.arange(N)[None, None, :] < n[..., None])[:, :, None, :].expand(nb, 8, 128, N)
    a = q.abs()
    sym = torch.where(a > A, torch.full_like(q, NS - 1), q + A)
    # row class from row statistics (what a per-row static coder already knows)
    vf = valid.float(); cntr = vf.sum(-1).clamp_min(1)
    ma = (a.float() * vf).sum(-1) / cntr
    p0 = ((a == 0).float() * vf).sum(-1) / cntr
    cls = (torch.log2(ma + 1e-3) * 2 + 20).round().clamp(0, 31).long() * 16 + (p0 * 15.99).long()
    cls = cls[..., None].expand_as(q)
    # contexts
    prev = torch.cat([torch.full_like(a[..., :1], -1), a[..., :-1]], -1)
    c_prev = torch.where(prev < 0, 0, 1 + prev.clamp(max=4))                  # 0 first token, 1..5 -> |prev| 0,1,2,3,4+
    cs = torch.cumsum(a.float(), 2)
    k = 8
    prevdim = (cs - torch.cat([torch.zeros_like(cs[:, :, :k]), cs[:, :, :-k]], 2) - a.float())
    nd = torch.arange(128).clamp(max=k).float()[None, None, :, None]
    e_dim = prevdim / nd.clamp_min(1)
    c_dim = torch.where(nd == 0, 0, 1 + bucket(e_dim, [0.25, 0.5, 1.0, 1.5, 2.5, 4.0]))   # 0..7
    # token energy of the K block of the same layer/head (for V rows; K rows use 0)
    ek = (a.float().mean(2, keepdim=True)).expand_as(q).clone()
    isv = (torch.arange(nb) % 2 == 1)[:, None, None, None].expand_as(q)
    ekk = torch.zeros_like(ek); ekk[1::2] = ek[0::2]
    c_kv = torch.where(isv, 1 + bucket(ekk, [0.3, 0.6, 1.0, 1.6, 2.5]), 0)
    v = valid
    for name, ctx, nc in (("none", torch.zeros_like(q), 1), ("prev", c_prev, 6), ("dim8", c_dim, 8), ("kv", c_kv, 7),
                          ("prev*dim", c_prev * 8 + c_dim, 48), ("dim*kv", c_dim * 7 + c_kv, 56)):
        idx = ((cls * nc + ctx) * NS + sym)[v]
        t = torch.bincount(idx, minlength=NCLS * nc * NS).view(NCLS * nc, NS)
        acc[name] = acc.get(name, 0) + t
    hr = torch.zeros(nb, 8, 128, NS).scatter_add_(-1, sym, vf)
    rowbits += H(hr.view(-1, NS))
    nsym += int(v.sum())
base = H(acc["none"])
print("files %d  symbols %.1fM  escapes %d" % (len(files), nsym / 1e6, esc))
print("per-row empirical (optimistic current coder): %.3f bits/sym" % (rowbits / nsym))
print("pooled row-class, no context:               %.3f bits/sym" % (base / nsym))
for name in acc:
    if name == "none": continue
    b = H(acc[name]); print("  context %-9s %.3f bits/sym  saving vs pooled %.1f%%" % (name, b / nsym, 100 * (base - b) / base))
