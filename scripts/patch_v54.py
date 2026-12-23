"""v54 = v53 + KVC_CTX2 (lossless): for non-struct items, every (layer, K/V, head) block of 128 coefficient rows is
split by token energy (sum |q| over the 128 dims of the kept token > block median) into two classes; each row is coded
as two streams (one parametric table each). 1 bit per kept token per block of side info. Decoder detects "cls"."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)


rep('PACK = int(os.environ.get("KVC_PACK", "0"))',
    'CTX2 = int(os.environ.get("KVC_CTX2", "0"))   # >0: non-struct items: 2 token-energy classes per block (lossless)\n'
    'PACK = int(os.environ.get("KVC_PACK", "0"))')

rep("def encode_mask(bits_bool):\n",
    "def _ctx2_perm(cls, vb):\n"
    "    o0 = torch.argsort(torch.where(vb & ~cls, 0, 1).to(torch.int8), dim=1, stable=True)\n"
    "    o1 = torch.argsort(torch.where(cls, 0, 1).to(torch.int8), dim=1, stable=True)\n"
    "    return o0, o1\n"
    "\n"
    "\n"
    "def encode_ctx2(q, n):\n"
    "    S, N = q.shape\n"
    "    B = S // 128\n"
    "    nb = n.view(B, 128)[:, 0].to(torch.int64)\n"
    "    vb = torch.arange(N, device=q.device)[None, :] < nb[:, None]\n"
    "    E = q.abs().view(B, 128, N).sum(1).float()\n"
    "    med = torch.nan_to_num(torch.where(vb, E, torch.full_like(E, float(\"nan\"))).nanmedian(1).values, nan=0.0)\n"
    "    cls = (E > med[:, None]) & vb\n"
    "    o0, o1 = _ctx2_perm(cls, vb)\n"
    "    n1 = cls.sum(1)\n"
    "    n0 = nb - n1\n"
    "    qb = q.view(B, 128, N)\n"
    "    q0 = qb.gather(2, o0[:, None, :].expand(B, 128, N)).reshape(S, N)\n"
    "    q1 = qb.gather(2, o1[:, None, :].expand(B, 128, N)).reshape(S, N)\n"
    "    n2 = torch.cat([n0.repeat_interleave(128), n1.repeat_interleave(128)]).to(n.dtype)\n"
    "    e = encode(torch.cat([q0, q1], 0), n2)\n"
    "    e[\"cls\"] = _packbits(cls[vb])\n"
    "    return e\n"
    "\n"
    "\n"
    "def decode_ctx2(e, n, N):\n"
    "    S = n.shape[0]\n"
    "    B = S // 128\n"
    "    dev = n.device\n"
    "    nb = n.view(B, 128)[:, 0].to(torch.int64)\n"
    "    vb = torch.arange(N, device=dev)[None, :] < nb[:, None]\n"
    "    cls = torch.zeros(B, N, dtype=torch.bool, device=dev)\n"
    "    tot = int(nb.sum())\n"
    "    if tot:\n"
    "        cls[vb] = _unpackbits(e[\"cls\"].to(dev), tot).to(dev)\n"
    "    o0, o1 = _ctx2_perm(cls, vb)\n"
    "    n1 = cls.sum(1)\n"
    "    n0 = nb - n1\n"
    "    n2 = torch.cat([n0.repeat_interleave(128), n1.repeat_interleave(128)]).to(n.dtype)\n"
    "    q2 = decode(e, n2, N)\n"
    "    f0 = q2[:S].view(B, 128, N).gather(2, torch.argsort(o0, 1)[:, None, :].expand(B, 128, N))\n"
    "    f1 = q2[S:].view(B, 128, N).gather(2, torch.argsort(o1, 1)[:, None, :].expand(B, 128, N))\n"
    "    q = torch.where(cls[:, None, :], f1, f0)\n"
    "    return torch.where(vb[:, None, :], q, torch.zeros_like(q)).reshape(S, N)\n"
    "\n"
    "\n"
    "def encode_mask(bits_bool):\n")

rep("            groups.append(encode(torch.cat(rows, 0), torch.cat(ns, 0)))\n",
    "            qg, ng = torch.cat(rows, 0), torch.cat(ns, 0)\n"
    "            eg = encode(qg, ng)\n"
    "            if getattr(self, \"_ctx2\", False):   # keep the two-class coding only where it is smaller (per group)\n"
    "                e2 = encode_ctx2(qg, ng)\n"
    "                if _esize(e2) < _esize(eg):\n"
    "                    eg = e2\n"
    "            groups.append(eg)\n")
rep("def encode_mask(bits_bool):\n",
    "def _esize(e):\n"
    "    return sum(int(v.numel()) * v.element_size() for v in e.values())\n"
    "\n"
    "\n"
    "def encode_mask(bits_bool):\n")
rep("        q = decode(e, n, Nmax)\n",
    "        q = (decode_ctx2 if \"cls\" in e else decode)(e, n, Nmax)\n")
rep("        hi_enc = hi\n",
    "        hi_enc = hi\n"
    "        self._ctx2 = CTX2 > 0 and sforce is None\n")
# init self-test of the ctx2 round trip (only when enabled)
rep("            assert torch.equal(decode(encode(q_, nn_), nn_, n_), q_), \"rANS self-test failed\"\n",
    "            assert torch.equal(decode(encode(q_, nn_), nn_, n_), q_), \"rANS self-test failed\"\n"
    "        if CTX2 > 0:\n"
    "            for n_ in (1, 17, 40):\n"
    "                nn_ = torch.tensor([n_, max(0, n_ - 5)], device=\"cuda\", dtype=torch.int32).repeat_interleave(128)\n"
    "                q_ = torch.randint(-3, 4, (256, n_), device=\"cuda\", dtype=torch.int32)\n"
    "                q_ = torch.where(torch.arange(n_, device=\"cuda\")[None, :] < nn_[:, None], q_, torch.zeros_like(q_))\n"
    "                assert torch.equal(decode_ctx2(encode_ctx2(q_, nn_), nn_, n_), q_), \"ctx2 self-test failed\"\n")

open(p, "w").write(s)
print("patched v54")
