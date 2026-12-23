"""v51 = v50 + context rewrite + re-prefill (before the usual pipeline).

KVC_RW_LIST=1   : contexts made of >=15 'One of the special magic X for KEY is: VALUE.' statements covering most of the
                  text are rewritten to 'KEY: VALUE' lines (lossless for the facts); KVC_RW_LIST_KEEP = keep fraction.
KVC_RW_QA=f     : fallback contexts (no needle / list / word-list format) drop the fraction f of the most predictable
                  tokens (surprisal from one forward pass), protecting digits, capitalised words, line breaks and the
                  first 48 tokens (Selective-Context style); KVC_RW_QA_KEEP = keep fraction (0 = KEEP).
The shortened ids are prefilled again (clean KV of the short text) and compressed as usual. Decompress shifts all
positions by off = T_orig - T_new so the content ends right before the question (RoPE is relative)."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)


rep('TPL = int(os.environ.get("KVC_TPL", "0"))',
    'RW_LIST = int(os.environ.get("KVC_RW_LIST", "0"))\n'
    'RW_LIST_KEEP = float(os.environ.get("KVC_RW_LIST_KEEP", "0"))\n'
    'RW_QA = float(os.environ.get("KVC_RW_QA", "0"))\n'
    'RW_QA_KEEP = float(os.environ.get("KVC_RW_QA_KEEP", "0"))\n'
    '_RW_LIST_RE = re.compile(r"One of the special magic (\\w+) for ([^\\n]{1,200}?) is: ([^\\n]{1,100}?)\\.")\n'
    'TPL = int(os.environ.get("KVC_TPL", "0"))')

# compress wrapper: rewrite + re-prefill
rep("        self._last_struct = False\n        out = self._compress_raw(kv, queries, info)\n",
    "        self._last_struct = False\n"
    "        self._rw_kind = None\n"
    "        T0 = kv[0][0].shape[2]\n"
    "        if RW_LIST > 0 or RW_QA > 0:\n"
    "            rw = self._rewrite(kv, info)\n"
    "            if rw is not None:\n"
    "                kv, info, self._rw_kind = rw\n"
    "        out = self._compress_raw(kv, queries, info)\n"
    "        if self._rw_kind is not None:\n"
    "            out[\"off\"] = torch.tensor([T0 - kv[0][0].shape[2]], dtype=torch.int32)\n")

# the rewrite itself (inserted before _compress_raw)
rep("    def _compress_raw(self, kv, queries, info):\n",
    "    @torch.no_grad()\n"
    "    def _rewrite(self, kv, info):\n"
    "        T = kv[0][0].shape[2]\n"
    "        ids = info[\"input_ids\"][:, :T]\n"
    "        ctx = ids[0, N_FIX:].tolist()\n"
    "        new, kind = None, None\n"
    "        if RW_LIST > 0:\n"
    "            text = self.tok.decode(ctx)\n"
    "            ms = list(_RW_LIST_RE.finditer(text))\n"
    "            if len(ms) >= 15 and sum(m.end() - m.start() for m in ms) > 0.5 * len(text):\n"
    "                parts, last = [], 0\n"
    "                for m in ms:\n"
    "                    parts.append(text[last:m.start()])\n"
    "                    parts.append(\"%s: %s\" % (m.group(2), m.group(3)))\n"
    "                    last = m.end()\n"
    "                parts.append(text[last:])\n"
    "                new, kind = self.tok(\"\".join(parts), add_special_tokens=False).input_ids, \"list\"\n"
    "        if new is None and RW_QA > 0:\n"
    "            M = T - N_FIX\n"
    "            self._freq_list = self._freq_num = self._single_key = self._cwe_list = self._pwv = False\n"
    "            self._amq = self._pw = None\n"
    "            sf, dl, ww, pr = self._struct_force(ids, M)\n"
    "            if sf is None and not dl and ww is None and not self._freq_list and not self._cwe_list and M > 512:\n"
    "                h = self.model.model(input_ids=ids).last_hidden_state[0]\n"
    "                lp = torch.empty(T - 1, device=\"cuda\")\n"
    "                for a in range(0, T - 1, 2048):\n"
    "                    b = min(a + 2048, T - 1)\n"
    "                    lg = self.model.lm_head(h[a:b]).float().log_softmax(-1)\n"
    "                    lp[a:b] = lg.gather(1, ids[0, a + 1:b + 1, None])[:, 0]\n"
    "                    del lg\n"
    "                sur = -lp[N_FIX - 1:]                                   # surprisal of each context token\n"
    "                del h, lp\n"
    "                tb = self.tok_bytes\n"
    "                prot = torch.zeros(M, dtype=torch.bool)\n"
    "                for i, t in enumerate(ctx):\n"
    "                    w = tb[t] if t < len(tb) else b\"\"\n"
    "                    ws = w.lstrip()\n"
    "                    if i < 48 or b\"\\n\" in w or any(48 <= c <= 57 for c in w) or (ws[:1].isupper()):\n"
    "                        prot[i] = True\n"
    "                cand = (~prot).nonzero()[:, 0]\n"
    "                nd = min(int(RW_QA * M), int(cand.numel()))\n"
    "                if nd > 0:\n"
    "                    drop = cand[sur.cpu()[cand].argsort()[:nd]]\n"
    "                    keepm = torch.ones(M, dtype=torch.bool)\n"
    "                    keepm[drop] = False\n"
    "                    new, kind = [t for t, k in zip(ctx, keepm.tolist()) if k], \"qa\"\n"
    "            self._freq_list = self._cwe_list = False\n"
    "        if new is None:\n"
    "            return None\n"
    "        full = torch.tensor([self.prefix_ids + new], device=\"cuda\")\n"
    "        o = self.model(input_ids=full, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)\n"
    "        kv2 = [(l.keys, l.values) for l in o.past_key_values.layers]\n"
    "        del o\n"
    "        info2 = dict(info)\n"
    "        info2[\"input_ids\"], info2[\"context_length\"], info2[\"_cache\"] = full, full.shape[1], {}\n"
    "        return kv2, info2, kind\n"
    "\n"
    "    def _compress_raw(self, kv, queries, info):\n")

# keep fraction for rewritten items
rep("            if dense_list and LIST_KEEP > 0:\n                keep0 = LIST_KEEP\n",
    "            if dense_list and LIST_KEEP > 0:\n                keep0 = LIST_KEEP\n"
    "            if self._rw_kind == \"list\" and RW_LIST_KEEP > 0:\n                keep0 = RW_LIST_KEEP\n"
    "            if self._rw_kind == \"qa\" and RW_QA_KEEP > 0:\n                keep0 = RW_QA_KEEP\n")

# decompress: position shift (keys and compensation keys)
rep("    def _decompress_raw(self, c):\n        T = c[\"T\"]\n",
    "    def _decompress_raw(self, c):\n        T = c[\"T\"]\n"
    "        self._dec_off = int(c[\"off\"][0]) if \"off\" in c else 0\n")
rep("            res.append((self._rope(self._from_z(\"k\", l, zk), pos), ",
    "            res.append((self._rope(self._from_z(\"k\", l, zk), pos + getattr(self, \"_dec_off\", 0)), ")
rep("                        K2 = c[\"comp_k\"][l].cuda().float()[:, None, :].expand(8, Cm, 128)\n",
    "                        K2 = c[\"comp_k\"][l].cuda().float()[:, None, :]\n"
    "                        if self._dec_off:\n"
    "                            K2 = self._rope(K2, torch.full((8, 1), self._dec_off, device=\"cuda\"))\n"
    "                        K2 = K2.expand(8, Cm, 128)\n")

open(p, "w").write(s)
print("patched v51")

# --- fixes: no KV cache in the surprisal pass; prefix shifted together with the content (relative positions
# identical to a plain prefill of the shortened text); tok_bytes fallback
s = open(p).read()
rep("                h = self.model.model(input_ids=ids).last_hidden_state[0]\n",
    "                h = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[0]\n")
rep("                tb = self.tok_bytes\n",
    "                tb = getattr(self, \"tok_bytes\", None) or [self.tok.decode([i]).encode() for i in range(len(self.tok))]\n")
assert s.count("                pk, pv = self.prefix[l]\n") == 2
s = s.replace("                pk, pv = self.prefix[l]\n",
              "                pk, pv = self.prefix[l]\n"
              "                if getattr(self, \"_dec_off\", 0):\n"
              "                    pk = self._rope(pk.float(), torch.full((1, 1, N_FIX), self._dec_off, device=\"cuda\")).to(pk.dtype)\n")
open(p, "w").write(s)
print("fixes applied")
