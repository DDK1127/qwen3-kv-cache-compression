"""Vectorised static rANS on GPU (Triton). One independent stream per row; all rows same length N.
Per-row model: discretised Laplace(center c, scale b) over alphabet [c-K, c+K] + escape symbol.
Escaped values are stored raw (int32) in row-major order of occurrence.
This module is inlined into submissions (copy the code) — keep it dependency-free besides torch/triton.
"""
import torch
import triton
import triton.language as tl

PROB_BITS = 15
PROB_SCALE = 1 << PROB_BITS
RANS_L = 1 << 23
KMAX = 255


@triton.jit
def _rans_enc_kernel(sym_ptr, start_ptr, freq_ptr, out_ptr, len_ptr, S, N, A, CAP,
                     PROB_BITS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    m = rows < S
    rows64 = rows.to(tl.int64)
    x = tl.full([BLOCK], 1 << 23, tl.int64)
    ptr = tl.zeros([BLOCK], tl.int64)
    xmax_base = ((1 << 23) >> PROB_BITS) << 8
    for j in range(0, N):
        i = N - 1 - j
        s = tl.load(sym_ptr + rows64 * N + i, mask=m, other=0).to(tl.int64)
        st = tl.load(start_ptr + rows64 * A + s, mask=m, other=0).to(tl.int64)
        fr = tl.load(freq_ptr + rows64 * A + s, mask=m, other=1).to(tl.int64)
        xmax = xmax_base * fr
        for _ in tl.static_range(3):
            emit = (x >= xmax) & m
            tl.store(out_ptr + rows64 * CAP + ptr, (x & 255).to(tl.uint8), mask=emit)
            ptr = tl.where(emit, ptr + 1, ptr)
            x = tl.where(emit, x >> 8, x)
        x = (x // fr) * (1 << PROB_BITS) + (x % fr) + st
    for b in tl.static_range(4):
        tl.store(out_ptr + rows64 * CAP + ptr, ((x >> (8 * b)) & 255).to(tl.uint8), mask=m)
        ptr = ptr + 1
    tl.store(len_ptr + rows, ptr.to(tl.int32), mask=m)


@triton.jit
def _rans_dec_kernel(buf_ptr, off_ptr, len_ptr, cum_ptr, sym_out_ptr, S, N, A,
                     PROB_BITS: tl.constexpr, LOG_A: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    m = rows < S
    rows64 = rows.to(tl.int64)
    base = tl.load(off_ptr + rows, mask=m, other=0).to(tl.int64)
    ln = tl.load(len_ptr + rows, mask=m, other=4).to(tl.int64)
    p = base + ln            # bytes are consumed backwards from the end
    x = tl.zeros([BLOCK], tl.int64)
    for b in tl.static_range(4):
        p = p - 1
        x = (x << 8) | tl.load(buf_ptr + p, mask=m, other=0).to(tl.int64)
    mask_p = (1 << PROB_BITS) - 1
    for i in range(0, N):
        slot = x & mask_p
        # binary search: largest s with cum[s] <= slot  (cum has A+1 entries per row, cum[0]=0, cum[A]=scale)
        lo = tl.zeros([BLOCK], tl.int64)
        hi = tl.full([BLOCK], 0, tl.int64) + A
        for _ in tl.static_range(LOG_A):
            mid = (lo + hi) // 2
            cm = tl.load(cum_ptr + rows64 * (A + 1) + mid, mask=m, other=0).to(tl.int64)
            go = cm <= slot
            lo = tl.where(go, mid, lo)
            hi = tl.where(go, hi, mid)
        s = lo
        st = tl.load(cum_ptr + rows64 * (A + 1) + s, mask=m, other=0).to(tl.int64)
        fr = tl.load(cum_ptr + rows64 * (A + 1) + s + 1, mask=m, other=1).to(tl.int64) - st
        tl.store(sym_out_ptr + rows64 * N + i, s.to(tl.int16), mask=m)
        x = fr * (x >> PROB_BITS) + slot - st
        for _ in tl.static_range(3):
            need = (x < (1 << 23)) & m & (p > base)
            p = tl.where(need, p - 1, p)
            byte = tl.load(buf_ptr + p, mask=need, other=0).to(tl.int64)
            x = tl.where(need, (x << 8) | byte, x)


def build_tables(center, scale, K):
    """center int32 [S], scale fp16 [S] (Laplace b in quant units), K int32 [S] -> (freq [S,A], cum [S,A+1]) int32.
    Alphabet index a in [0, 2K] <-> value center + a - K ; index A-1 = escape. A = 2*KMAX+2 (padded)."""
    S = center.shape[0]
    A = 2 * KMAX + 2
    dev = center.device
    b = scale.float().clamp_min(0.02)[:, None]
    a = torch.arange(A - 1, device=dev)[None, :] - K[:, None]             # offset from center
    valid = a.abs() <= K[:, None]
    t = a.float()
    cdf = lambda u: torch.where(u < 0, 0.5 * torch.exp(u / b), 1 - 0.5 * torch.exp(-u / b))
    p = (cdf(t + 0.5) - cdf(t - 0.5)).clamp_min(0) * valid
    n_sym = valid.sum(1, keepdim=True) + 1                                # +1 escape
    budget = PROB_SCALE - n_sym                                           # each symbol gets >=1
    pn = p / p.sum(1, keepdim=True).clamp_min(1e-30)
    f = torch.floor(pn * budget.float()).to(torch.int64) * valid + valid.to(torch.int64)
    esc = torch.ones(S, 1, dtype=torch.int64, device=dev)
    rem = PROB_SCALE - f.sum(1) - 1
    f[torch.arange(S, device=dev), K.long()] += rem                       # remainder -> center symbol
    freq = torch.cat([f, esc], 1)
    cum = torch.cat([torch.zeros(S, 1, dtype=torch.int64, device=dev), freq.cumsum(1)], 1)
    return freq.to(torch.int32), cum.to(torch.int32)


def encode(q):
    """q: int tensor [S, N] (cuda). returns dict of compact tensors."""
    S, N = q.shape
    q = q.to(torch.int64)
    center = q.median(1).values
    d = q - center[:, None]
    K = d.abs().amax(1).clamp(max=KMAX).to(torch.int32)
    scale = d.abs().float().mean(1).clamp_min(0.02).to(torch.float16)     # Laplace MLE (stored fp16)
    freq, cum = build_tables(center.to(torch.int32), scale, K)
    A = freq.shape[1]
    esc_mask = d.abs() > K[:, None]
    sym = torch.where(esc_mask, torch.full_like(d, A - 1), d + K[:, None]).to(torch.int32)
    escapes = q[esc_mask]                                                 # row-major order
    assert escapes.numel() == 0 or escapes.abs().max() < 2**31
    CAP = N * 2 + 8
    out = torch.empty(S, CAP, dtype=torch.uint8, device=q.device)
    lens = torch.empty(S, dtype=torch.int32, device=q.device)
    BLOCK = 64
    _rans_enc_kernel[(triton.cdiv(S, BLOCK),)](sym.contiguous(), cum[:, :-1].contiguous(), freq.contiguous(), out, lens,
                                               S, N, A, CAP, PROB_BITS=PROB_BITS, BLOCK=BLOCK)
    keep = torch.arange(CAP, device=q.device)[None, :] < lens[:, None]
    data = out[keep]
    center = center.to(torch.int32)
    return {"c": center.to(torch.int16) if center.abs().max() < 32767 else center, "b": scale,
            "K": K.to(torch.uint8), "len": lens, "data": data, "esc": escapes.to(torch.int32), "N": N}


def decode(e):
    center = e["c"].to(torch.int32)
    K = e["K"].to(torch.int32)
    N = e["N"]
    S = center.shape[0]
    freq, cum = build_tables(center, e["b"], K)
    A = freq.shape[1]
    lens = e["len"]
    offs = torch.zeros_like(lens, dtype=torch.int64)
    offs[1:] = lens.to(torch.int64).cumsum(0)[:-1]
    sym = torch.empty(S, N, dtype=torch.int16, device=center.device)
    BLOCK = 64
    LOG_A = int(A - 1).bit_length()
    _rans_dec_kernel[(triton.cdiv(S, BLOCK),)](e["data"], offs, lens, cum.contiguous(), sym, S, N, A,
                                               PROB_BITS=PROB_BITS, LOG_A=LOG_A, BLOCK=BLOCK)
    sym = sym.to(torch.int32)
    q = sym - K[:, None] + center[:, None]
    esc_mask = sym == (A - 1)
    if esc_mask.any():
        q[esc_mask] = e["esc"].to(torch.int32)
    return q


if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    S, N = 2048 * 6, 16000
    b = torch.rand(S, 1, device="cuda") * 4 + 0.05
    u = (torch.rand(S, N, device="cuda") - 0.5).clamp(-0.4999, 0.4999)
    x = -b * torch.sign(u) * torch.log1p(-2 * u.abs())          # Laplace samples
    q = torch.round(x).to(torch.int32)
    q[0, 5] = 1000; q[1, 7] = -999                               # force escapes
    torch.cuda.synchronize(); t = time.time()
    e = encode(q)
    torch.cuda.synchronize(); te = time.time() - t
    t = time.time()
    q2 = decode(e)
    torch.cuda.synchronize(); td = time.time() - t
    nbytes = e["data"].numel() + e["len"].numel() * 4 + S * 5 + e["esc"].numel() * 4
    # empirical entropy reference
    ent = 0.0
    for r in range(0, S, 97):
        c = torch.bincount((q[r] - q[r].min()).long()).float(); c = c[c > 0]; pr = c / c.sum()
        ent += float(-(pr * torch.log2(pr)).sum())
    ent /= len(range(0, S, 97))
    print(f"roundtrip exact: {torch.equal(q, q2)}  enc {te:.2f}s dec {td:.2f}s  "
          f"bits/elem {8 * nbytes / (S * N):.3f}  (empirical entropy ≈ {ent:.3f})")
    # second call (no JIT)
    torch.cuda.synchronize(); t = time.time(); e = encode(q); torch.cuda.synchronize(); te = time.time() - t
    t = time.time(); q2 = decode(e); torch.cuda.synchronize(); td = time.time() - t
    print(f"warm: enc {te:.2f}s dec {td:.2f}s exact {torch.equal(q, q2)}")
