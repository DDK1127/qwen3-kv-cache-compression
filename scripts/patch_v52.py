"""v52 = v51 + KVC_TPL_REST for template-matched needle items (struct mode, not lists):
1: the rest budget (STRUCT_R share of non-forced entries) is picked only inside the template region [0, d), whose KV
   is rebuilt at init and costs no payload; nothing outside the forced spans is kept after d.
2: the whole template region is kept (free) and nothing but the forced spans after d."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)


rep('TPL_MIN = int(os.environ.get("KVC_TPL_MIN", "32"))',
    'TPL_MIN = int(os.environ.get("KVC_TPL_MIN", "32"))\n'
    'TPL_REST = int(os.environ.get("KVC_TPL_REST", "0"))   # 1: rest picked inside the template region only; 2: whole region kept')

rep("    @torch.no_grad()\n    def _rewrite(self, kv, info):\n",
    "    def _tpl_match(self, ids, M):\n"
    "        best, bj = 0, -1\n"
    "        for j, (t, _) in enumerate(self.tpl):\n"
    "            n = min(int(t.numel()), M)\n"
    "            ne = (ids[0, N_FIX:N_FIX + n] != t[:n]).nonzero()\n"
    "            d = int(ne[0, 0]) if ne.numel() else n\n"
    "            if d > best:\n"
    "                best, bj = d, j\n"
    "        return (bj, best) if best >= TPL_MIN else None\n"
    "\n"
    "    @torch.no_grad()\n    def _rewrite(self, kv, info):\n")

rep("                keep_frac, lo_frac = min(keep_frac, (nf + rest * (M - nf)) / M), 0.0\n",
    "                keep_frac, lo_frac = min(keep_frac, (nf + rest * (M - nf)) / M), 0.0\n"
    "                tm_ = self._tpl_match(ids, M) if (TPL > 0 and TPL_REST > 0 and self.tpl and not dense_list) else None\n"
    "                if tm_ is not None:\n"
    "                    td = tm_[1]\n"
    "                    sc[:, :, td:].masked_fill_(~sforce[td:], float(\"-inf\"))\n"
    "                    if TPL_REST == 1:\n"
    "                        keep_frac = min(keep_frac, (nf + td - float(sforce[:td].sum())) / M)\n"
    "                    else:\n"
    "                        sc[:, :, :td] = float(\"inf\")\n"
    "                        keep_frac = min(0.95, (td + float(sforce[td:].sum())) / M)\n")

open(p, "w").write(s)
print("patched v52")
