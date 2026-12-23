"""Roundtrip test of the rANS functions embedded in a submission's compress.py (default subs/v8)."""
import importlib.util, io, sys, time
import torch
path = sys.argv[1] if len(sys.argv) > 1 else "subs/v8/compress.py"
spec = importlib.util.spec_from_file_location("c", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
torch.manual_seed(0)
S, N = 4096, 3000
n = torch.randint(0, N + 1, (S,), device="cuda"); n[0] = 0; n[1] = N; n[2] = 1
b = torch.rand(S, 1, device="cuda") * 3
b[3:600] = 0.0                                     # many constant (all-center) rows
u = (torch.rand(S, N, device="cuda") - 0.5).clamp(-0.4999, 0.4999)
q = torch.round(-b * torch.sign(u) * torch.log1p(-2 * u.abs())).to(torch.int32) + torch.randint(-3, 4, (S, 1), device="cuda")
q[1, 5] = 3000; q[700, 7] = -5000                  # escapes
valid = torch.arange(N, device="cuda")[None, :] < n[:, None]
q = torch.where(valid, q, torch.zeros_like(q))
e = m.encode(q, n); torch.cuda.synchronize()
t = time.time(); e = m.encode(q, n); torch.cuda.synchronize(); te = time.time() - t
t = time.time(); q2 = m.decode(e, n, N); torch.cuda.synchronize(); td = time.time() - t
buf = io.BytesIO(); torch.save(e, buf)
hdr = sum(v.numel() * v.element_size() for k, v in e.items() if k not in ("data", "esc"))
print("exact:", torch.equal(q, q2), f"enc {te:.3f}s dec {td:.3f}s", "dtypes:", {k: str(v.dtype) for k, v in e.items()},
      f"header bytes/stream {hdr / S:.2f}", f"data bytes {e['data'].numel()}", f"saved total {buf.getbuffer().nbytes}")
