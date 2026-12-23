"""v53 += KVC_RW_LIST_STEP: quantisation step multiplier for rewritten (KEY: VALUE) lists, via the existing
list_step field (decoder already applies it). Default 1 = unchanged."""
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)
rep('RW_LIST_KEEP = float(os.environ.get("KVC_RW_LIST_KEEP", "0"))',
    'RW_LIST_KEEP = float(os.environ.get("KVC_RW_LIST_KEEP", "0"))\n'
    'RW_LIST_STEP = float(os.environ.get("KVC_RW_LIST_STEP", "1"))   # step multiplier for rewritten lists')
rep('        if dense_list and precise is None and LIST_STEP != 1.0:\n',
    '        if self._rw_kind == "list" and RW_LIST_STEP != 1.0 and pcls is None:\n'
    '            out["list_step"] = RW_LIST_STEP\n'
    '            self._pw = torch.full((M,), RW_LIST_STEP, device="cuda", dtype=torch.float32)\n'
    '        if dense_list and precise is None and LIST_STEP != 1.0:\n')
open(p, "w").write(s)
print("patched v53b")
