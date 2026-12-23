"""v58 = v57 + (a) KVC_QA_KONLY: QA step multiplier applied to K only (V untouched), flag "pwk" in payload;
(b) the coarse LO tier applies to plain (QA) items only; no tier map at all when lo_frac == 0 (lists/hits stay
byte-identical to v57 when KVC_LO > 0). Defaults leave the output identical to v57."""
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old)
    s = s.replace(old, new)
rep('QA_STEP = float(os.environ.get("KVC_QA_STEP", "1"))',
    'QA_STEP = float(os.environ.get("KVC_QA_STEP", "1"))\n'
    'QA_KONLY = int(os.environ.get("KVC_QA_KONLY", "0"))   # 1: QA_STEP coarsens K only')
rep('        self._pw = None\n        self._pwv = False\n',
    '        self._pw = None\n        self._pwv = False\n        self._pwk = False\n')
rep('            out["list_step"] = QA_STEP\n            self._pw = torch.full((M,), QA_STEP, device="cuda", dtype=torch.float32)\n',
    '            out["list_step"] = QA_STEP\n            self._pw = torch.full((M,), QA_STEP, device="cuda", dtype=torch.float32)\n'
    '            if QA_KONLY:\n                self._pwk = True\n                out["pwk"] = 1\n')
rep('                    sk, sv = (sk, sv * w) if self._pwv else (sk * w, sv * w)\n',
    '                    sk, sv = (sk, sv * w) if self._pwv else ((sk * w, sv) if getattr(self, "_pwk", False) else (sk * w, sv * w))\n')
rep('                sk, sv = (sk, sv * w) if getattr(self, "_pwv", False) else (sk * w, sv * w)\n',
    '                sk, sv = (sk, sv * w) if getattr(self, "_pwv", False) else ((sk * w, sv) if getattr(self, "_pwk", False) else (sk * w, sv * w))\n')
rep('        self._pwv = bool(c.get("pwv", 0))\n',
    '        self._pwv = bool(c.get("pwv", 0))\n        self._pwk = bool(c.get("pwk", 0))\n')
rep('            keep_frac, lo_frac = min(0.95, keep0 * ks), LO * ks\n',
    '            keep_frac, lo_frac = min(0.95, keep0 * ks), LO * ks\n'
    '            if self._rw_kind == "list" or dense_list or self._cwe_list or word_weights is not None:\n'
    '                lo_frac = 0.0   # coarse tier only for plain (QA) items\n')
rep('& ~hi if LO > 0 else None', '& ~hi if (LO > 0 and lo_frac > 0) else None')
open(p, "w").write(s)
print("patched v58")
