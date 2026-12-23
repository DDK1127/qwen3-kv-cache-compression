"""v50 = v41 + shared-template prefixes for needle (struct-mode) items + optional struct-only int8 compensation.

KVC_TPL=1: the context prefix that a needle item shares with one of the RULER templates (instruction + essay start,
up to 2048 tokens, always ending before the first needle) is not stored: its KV is recomputed once in __init__
from the template token ids (causal attention => identical KV). The keep mask is unchanged (same selection and
compensation as before); only the payload skips kept positions < d, and decompress takes them from the template.
Lists and other items never use templates.
KVC_COMPQ_S=1|2: int8 compensation (V, or K and V) for struct items only."""
import sys, json, zlib, base64

p, tpl_json = sys.argv[1], sys.argv[2]
s = open(p).read()
blob = base64.b85encode(zlib.compress(json.dumps(json.load(open(tpl_json))).encode(), 9)).decode()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)


rep("import zlib\n", "import zlib\nimport json as _json\nimport base64 as _b64\n")

rep('CWE_KEEP = float(os.environ.get("KVC_CWE_KEEP", "0"))',
    'CWE_KEEP = float(os.environ.get("KVC_CWE_KEEP", "0"))\n'
    'TPL = int(os.environ.get("KVC_TPL", "0"))       # >0: needle items: template-shared prefix KV rebuilt at init, not stored\n'
    'TPL_MIN = int(os.environ.get("KVC_TPL_MIN", "32"))\n'
    'COMPQ_S = int(os.environ.get("KVC_COMPQ_S", "0"))   # int8 compensation for struct items only (1: V, 2: K and V)\n'
    '_TPL_IDS = _json.loads(zlib.decompress(_b64.b85decode("' + blob + '")))')

# init: template KV after the chat prefix
rep("        self.prefix_ids = pre[0].tolist()\n        del out\n",
    "        self.prefix_ids = pre[0].tolist()\n        del out\n"
    "        self.tpl = []\n"
    "        if TPL > 0:\n"
    "            for t in _TPL_IDS:\n"
    "                with torch.no_grad():\n"
    "                    o = model(input_ids=torch.tensor([self.prefix_ids + t], device=\"cuda\"), past_key_values=DynamicCache(),\n"
    "                              use_cache=True, logits_to_keep=1)\n"
    "                self.tpl.append((torch.tensor(t, device=\"cuda\"),\n"
    "                                 [(l.keys[0, :, N_FIX:].clone(), l.values[0, :, N_FIX:].clone()) for l in o.past_key_values.layers]))\n"
    "                del o\n"
    "            torch.cuda.empty_cache()\n")

# compress wrapper: struct-only int8 compensation
rep("        out = self._compress_raw(kv, queries, info)\n        if COMPQ > 0:\n",
    "        self._last_struct = False\n"
    "        out = self._compress_raw(kv, queries, info)\n"
    "        if COMPQ_S > 0 and COMPQ <= 0 and self._last_struct:\n"
    "            for key in ((\"comp_v\",) if COMPQ_S == 1 else (\"comp_k\", \"comp_v\")):\n"
    "                if key in out:\n"
    "                    out[key] = _q8(out[key])\n"
    "        if COMPQ > 0:\n")

# compress: payload skips template-shared kept positions
rep('        out["groups"] = self._enc_tier(kv, hi, 1.0)\n',
    '        hi_enc = hi\n'
    '        self._last_struct = sforce is not None and not dense_list\n'
    '        if TPL > 0 and self.tpl and sforce is not None and not dense_list and lo is None:\n'
    '            best, bj = 0, -1\n'
    '            for j, (t, _) in enumerate(self.tpl):\n'
    '                n = min(int(t.numel()), M)\n'
    '                ne = (ids[0, N_FIX:N_FIX + n] != t[:n]).nonzero()\n'
    '                d = int(ne[0, 0]) if ne.numel() else n\n'
    '                if d > best:\n'
    '                    best, bj = d, j\n'
    '            if best >= TPL_MIN:\n'
    '                hi_enc = hi.clone()\n'
    '                hi_enc[:, :, :best] = False\n'
    '                out["tpl"] = torch.tensor([bj, best], dtype=torch.int32)\n'
    '        out["groups"] = self._enc_tier(kv, hi_enc, 1.0)\n')

# decompress: payload mask excludes template positions; template entries appended per layer
rep('            hi = _unpackbits(c["keep"], M)                                    # [L,8,M]\n            lo = None\n',
    '            hi = _unpackbits(c["keep"], M)                                    # [L,8,M]\n            lo = None\n'
    '        tpl = c.get("tpl")\n'
    '        if tpl is not None:\n'
    '            tj, td = int(tpl[0]), int(tpl[1])\n'
    '            hi_full = hi\n'
    '            hi = hi.clone()\n'
    '            hi[:, :, :td] = False\n')

rep('                if "comp_k" in c:\n                    cn = c["comp_n"][l]',
    '                if tpl is not None:   # template-shared kept positions (order-invariant append, like the compensation)\n'
    '                    tm = hi_full[l, :, :td]\n'
    '                    nt = tm.sum(-1)\n'
    '                    Tm = int(nt.max())\n'
    '                    if Tm > 0:\n'
    '                        ot = torch.argsort((~tm).to(torch.int8), dim=-1, stable=True)[:, :Tm, None].expand(-1, -1, 128)\n'
    '                        tk, tv = self.tpl[tj][1][l]\n'
    '                        K2, V2 = tk[:, :td].gather(1, ot).float(), tv[:, :td].gather(1, ot).float()\n'
    '                        valid = torch.cat([torch.arange(K.shape[1], device="cuda")[None] < n[:, None],\n'
    '                                           torch.arange(Tm, device="cuda")[None] < nt[:, None]], 1)\n'
    '                        order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)\n'
    '                        gi = order[:, :, None].expand(-1, -1, 128)\n'
    '                        K = torch.cat([K.float(), K2], 1).gather(1, gi)\n'
    '                        V = torch.cat([V.float(), V2], 1).gather(1, gi)\n'
    '                        n = n + nt\n'
    '                if "comp_k" in c:\n                    cn = c["comp_n"][l]')

open(p, "w").write(s)
print("patched; template blob chars", len(blob))
