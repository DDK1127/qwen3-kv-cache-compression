"""Variable-length-row static rANS (GPU, Triton). Row r has n[r] valid symbols stored left-aligned in q[r, :n[r]].
Same Laplace model as rans.py but statistics are computed over valid entries only."""
import torch
import triton
import triton.language as tl

PROB_BITS = 15
PROB_SCALE = 1 << PROB_BITS
KMAX = 255


@triton.jit
def _enc_var(sym_ptr, nrow_ptr, start_ptr, freq_ptr, out_ptr, len_ptr, S, N, A, CAP,
             PROB_BITS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    m = rows < S
    rows64 = rows.to(tl.int64)
    nr = tl.load(nrow_ptr + rows, mask=m, other=0).to(tl.int64)
    x = tl.full([BLOCK], 1 << 23, tl.int64)
    ptr = tl.zeros([BLOCK], tl.int64)
    xmax_base = ((1 << 23) >> PROB_BITS) << 8
    for j in range(0, N):
        i = nr - 1 - j
        act = m & (i >= 0)
        s = tl.load(sym_ptr + rows64 * N + i, mask=act, other=0).to(tl.int64)
        st = tl.load(start_ptr + rows64 * A + s, mask=act, other=0).to(tl.int64)
        fr = tl.load(freq_ptr + rows64 * A + s, mask=act, other=1).to(tl.int64)
        xmax = xmax_base * fr
        for _ in tl.static_range(3):
            emit = (x >= xmax) & act
            tl.store(out_ptr + rows64 * CAP + ptr, (x & 255).to(tl.uint8), mask=emit)
            ptr = tl.where(emit, ptr + 1, ptr)
            x = tl.where(emit, x >> 8, x)
        x = tl.where(act, (x // fr) * (1 << PROB_BITS) + (x % fr) + st, x)
    for b in tl.static_range(4):
        tl.store(out_ptr + rows64 * CAP + ptr, ((x >> (8 * b)) & 255).to(tl.uint8), mask=m)
        ptr = ptr + 1
    tl.store(len_ptr + rows, ptr.to(tl.int32), mask=m)


@triton.jit
def _dec_var(buf_ptr, off_ptr, len_ptr, nrow_ptr, cum_ptr, sym_out_ptr, S, N, A,
             PROB_BITS: tl.constexpr, LOG_A: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    m = rows < S
    rows64 = rows.to(tl.int64)
    nr = tl.load(nrow_ptr + rows, mask=m, other=0).to(tl.int64)
    base = tl.load(off_ptr + rows, mask=m, other=0).to(tl.int64)
    ln = tl.load(len_ptr + rows, mask=m, other=4).to(tl.int64)
    p = base + ln
    x = tl.zeros([BLOCK], tl.int64)
    for b in tl.static_range(4):
        p = p - 1
        x = (x << 8) | tl.load(buf_ptr + p, mask=m, other=0).to(tl.int64)
    mask_p = (1 << PROB_BITS) - 1
    for i in range(0, N):
        act = m & (i < nr)
        slot = x & mask_p
        lo = tl.zeros([BLOCK], tl.int64)
        hi = tl.full([BLOCK], 0, tl.int64) + A
        for _ in tl.static_range(LOG_A):
            mid = (lo + hi) // 2
            cm = tl.load(cum_ptr + rows64 * (A + 1) + mid, mask=act, other=0).to(tl.int64)
            go = cm <= slot
            lo = tl.where(go, mid, lo)
            hi = tl.where(go, hi, mid)
        s = lo
        st = tl.load(cum_ptr + rows64 * (A + 1) + s, mask=act, other=0).to(tl.int64)
        fr = tl.load(cum_ptr + rows64 * (A + 1) + s + 1, mask=act, other=1).to(tl.int64) - st
        tl.store(sym_out_ptr + rows64 * N + i, s.to(tl.int16), mask=act)
        x = tl.where(act, fr * (x >> PROB_BITS) + slot - st, x)
        for _ in tl.static_range(3):
            need = (x < (1 << 23)) & act & (p > base)
            p = tl.where(need, p - 1, p)
            byte = tl.load(buf_ptr + p, mask=need, other=0).to(tl.int64)
            x = tl.where(need, (x << 8) | byte, x)


def build_tables(center, scale, K):
    S = center.shape[0]
    A = 2 * KMAX + 2
    dev = center.device
    b = scale.float().clamp_min(0.02)[:, None]
    a = torch.arange(A - 1, device=dev)[None, :] - K[:, None]
    valid = a.abs() <= K[:, None]
    t = a.float()
    cdf = lambda u: torch.where(u < 0, 0.5 * torch.exp(u / b), 1 - 0.5 * torch.exp(-u / b))
    p = (cdf(t + 0.5) - cdf(t - 0.5)).clamp_min(0) * valid
    n_sym = valid.sum(1, keepdim=True) + 1
    budget = PROB_SCALE - n_sym
    pn = p / p.sum(1, keepdim=True).clamp_min(1e-30)
    f = torch.floor(pn * budget.float()).to(torch.int64) * valid + valid.to(torch.int64)
    esc = torch.ones(S, 1, dtype=torch.int64, device=dev)
    rem = PROB_SCALE - f.sum(1) - 1
    f[torch.arange(S, device=dev), K.long()] += rem
    freq = torch.cat([f, esc], 1)
    cum = torch.cat([torch.zeros(S, 1, dtype=torch.int64, device=dev), freq.cumsum(1)], 1)
    return freq.to(torch.int32), cum.to(torch.int32)


def encode(q, n):
    """q int [S, N] (left-aligned, entries beyond n[r] ignored), n int [S]."""
    S, N = q.shape
    q = q.to(torch.int64)
    n = n.to(torch.int64)
    valid = torch.arange(N, device=q.device)[None, :] < n[:, None]
    qf = torch.where(valid, q.float(), torch.full_like(q, 0, dtype=torch.float32) * float("nan"))
    center = torch.nan_to_num(qf.nanmedian(1).values, nan=0.0).round().to(torch.int64)
    d = torch.where(valid, q - center[:, None], torch.zeros_like(q))
    K = d.abs().amax(1).clamp(max=KMAX).to(torch.int32)
    scale = (d.abs().float().sum(1) / n.clamp_min(1).float()).clamp_min(0.02).to(torch.float16)
    freq, cum = build_tables(center.to(torch.int32), scale, K)
    A = freq.shape[1]
    esc_mask = (d.abs() > K[:, None]) & valid
    sym = torch.where(esc_mask, torch.full_like(d, A - 1), d + K[:, None]).to(torch.int32)
    sym = torch.where(valid, sym, torch.zeros_like(sym))
    escapes = q[esc_mask]
    CAP = N * 2 + 8
    out = torch.empty(S, CAP, dtype=torch.uint8, device=q.device)
    lens = torch.empty(S, dtype=torch.int32, device=q.device)
    BLOCK = 64
    _enc_var[(triton.cdiv(S, BLOCK),)](sym.contiguous(), n.to(torch.int32).contiguous(), cum[:, :-1].contiguous(),
                                       freq.contiguous(), out, lens, S, N, A, CAP, PROB_BITS=PROB_BITS, BLOCK=BLOCK)
    keep = torch.arange(CAP, device=q.device)[None, :] < lens[:, None]
    center = center.to(torch.int32)
    return {"c": center.to(torch.int16) if center.abs().max() < 32767 else center, "b": scale,
            "K": K.to(torch.uint8), "len": lens, "data": out[keep], "esc": escapes.to(torch.int32)}


def decode(e, n, N):
    center = e["c"].to(torch.int32)
    K = e["K"].to(torch.int32)
    S = center.shape[0]
    freq, cum = build_tables(center, e["b"], K)
    A = freq.shape[1]
    lens = e["len"]
    offs = torch.zeros_like(lens, dtype=torch.int64)
    offs[1:] = lens.to(torch.int64).cumsum(0)[:-1]
    sym = torch.zeros(S, N, dtype=torch.int16, device=center.device)
    BLOCK = 64
    LOG_A = int(A - 1).bit_length()
    _dec_var[(triton.cdiv(S, BLOCK),)](e["data"], offs, lens, n.to(torch.int32).contiguous(), cum.contiguous(), sym,
                                       S, N, A, PROB_BITS=PROB_BITS, LOG_A=LOG_A, BLOCK=BLOCK)
    sym = sym.to(torch.int32)
    q = sym - K[:, None] + center[:, None]
    valid = torch.arange(N, device=q.device)[None, :] < n.to(q.device)[:, None]
    esc_mask = (sym == (A - 1)) & valid
    if esc_mask.any():
        q[esc_mask] = e["esc"].to(torch.int32)
    return torch.where(valid, q, torch.zeros_like(q))


if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    S, N = 4096, 12000
    n = torch.randint(0, N + 1, (S,), device="cuda")
    n[0] = 0; n[1] = N; n[2] = 1
    b = torch.rand(S, 1, device="cuda") * 4 + 0.05
    u = (torch.rand(S, N, device="cuda") - 0.5).clamp(-0.4999, 0.4999)
    q = torch.round(-b * torch.sign(u) * torch.log1p(-2 * u.abs())).to(torch.int32)
    q[1, 5] = 3000
    valid = torch.arange(N, device="cuda")[None, :] < n[:, None]
    q = torch.where(valid, q, torch.zeros_like(q))
    e = encode(q, n); torch.cuda.synchronize()
    t = time.time(); e = encode(q, n); torch.cuda.synchronize(); te = time.time() - t
    t = time.time(); q2 = decode(e, n, N); torch.cuda.synchronize(); td = time.time() - t
    print("var roundtrip exact:", torch.equal(q, q2), f"enc {te:.2f}s dec {td:.2f}s",
          f"bits/valid-elem {8 * e['data'].numel() / max(1, int(n.sum())):.3f}")
