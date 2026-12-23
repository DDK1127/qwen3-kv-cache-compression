"""v57 = v54 + KVC_QA_STEP: quantisation step multiplier for plain QA items only (not struct / dense / rewritten
lists, no per-position classes), via the existing list_step field. Default 1 = unchanged."""
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)
rep('RW_LIST_STEP = float(os.environ.get("KVC_RW_LIST_STEP", "1"))',
    'RW_LIST_STEP = float(os.environ.get("KVC_RW_LIST_STEP", "1"))\n'
    'QA_STEP = float(os.environ.get("KVC_QA_STEP", "1"))   # step multiplier for plain (QA) items')
rep('        if self._rw_kind == "list" and RW_LIST_STEP != 1.0 and pcls is None:\n',
    '        if QA_STEP != 1.0 and pcls is None and sforce is None and not dense_list and self._rw_kind != "list" \\\n'
    '                and word_weights is None and not self._cwe_list:\n'
    '            out["list_step"] = QA_STEP\n'
    '            self._pw = torch.full((M,), QA_STEP, device="cuda", dtype=torch.float32)\n'
    '        if self._rw_kind == "list" and RW_LIST_STEP != 1.0 and pcls is None:\n')
open(p, "w").write(s)
print("patched v57")
