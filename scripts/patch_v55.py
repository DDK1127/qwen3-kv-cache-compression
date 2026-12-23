"""v55 = v54 + per-item KK / PGATE. KVC_KKPG_NQA=1: KK and PGATE only for struct (needle) items and lists (dense or
rewritten); every other item (QA) is coded exactly as without them. KK use is signalled per item ("kk" field);
PGATE already is ("pgate" field). With KVC_KKPG_NQA=0 the behaviour is the old global one."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old)
    s = s.replace(old, new)


rep('CTX2 = int(os.environ.get("KVC_CTX2", "0"))',
    'KKPG_NQA = int(os.environ.get("KVC_KKPG_NQA", "0"))   # 1: KK/PGATE only for needle items and lists\n'
    'CTX2 = int(os.environ.get("KVC_CTX2", "0"))')

# per-item flags, decided once sforce / dense_list / rewrite kind are known (before the per-position step classes)
rep("        pcls = None   # per-position step class (1 bit per context position, shared by all layers/heads)\n",
    "        nonqa = sforce is not None or dense_list or self._rw_kind == \"list\"\n"
    "        self._kk_on = KK > 0 and (KKPG_NQA <= 0 or nonqa)\n"
    "        self._pg_on = PGATE > 0 and (KKPG_NQA <= 0 or nonqa)\n"
    "        pcls = None   # per-position step class (1 bit per context position, shared by all layers/heads)\n")
rep('            assert PGATE <= 0, "per-position steps not supported with PGATE"\n',
    '            assert not self._pg_on, "per-position steps not supported with PGATE"\n')
rep('        out = {"T": T}\n',
    '        out = {"T": T}\n'
    '        if self._kk_on:\n'
    '            out["kk"] = torch.ones(1, dtype=torch.uint8)\n')
rep("        if PRED > 0 and PGATE > 0:\n            out[\"pgate\"] = _packbits(self._pg_enc)\n",
    "        if PRED > 0 and self._pg_on:\n            out[\"pgate\"] = _packbits(self._pg_enc)\n")
# encoder (_enc_tier)
rep("        if pred and PGATE > 0:\n", "        if pred and getattr(self, \"_pg_on\", PGATE > 0):\n")
rep("                    if PGATE > 0 and torch.is_tensor(vp):\n", "                    if getattr(self, \"_pg_on\", PGATE > 0) and torch.is_tensor(vp):\n")
rep("                    if PGATE > 0:\n                        qk, g = _gate_pick(", "                    if getattr(self, \"_pg_on\", PGATE > 0):\n                        qk, g = _gate_pick(")
rep("                    if KK > 0 or self.joint_kv or self._kcap is not None:\n",
    "                    if getattr(self, \"_kk_on\", KK > 0) or self.joint_kv or self._kcap is not None:\n")
# shared K predictor + decoder
rep("        if KK <= 0 or li == 0 or prev_kg is None:\n", "        if not getattr(self, \"_kk_on\", KK > 0) or li == 0 or prev_kg is None:\n")
rep("                if KK > 0 or self.joint_kv:\n", "                if getattr(self, \"_kk_on\", KK > 0) or self.joint_kv:\n")
rep('        self._pg_dec = _unpackbits(c["pgate"], 128).view(-1, 2, 8, 128) if "pgate" in c else None\n',
    '        self._pg_dec = _unpackbits(c["pgate"], 128).view(-1, 2, 8, 128) if "pgate" in c else None\n'
    '        self._kk_on = KK > 0 and "kk" in c\n')

open(p, "w").write(s)
print("patched v55")
