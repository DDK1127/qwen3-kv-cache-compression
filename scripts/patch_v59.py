"""v59 = v58 + KVC_QA_KEEP: keep fraction for plain (QA) items only (not struct / dense / rewritten lists / cwe /
word-weighted / doc-precise items). Default 0 = unchanged (uses KEEP)."""
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
rep('QA_KONLY = int(os.environ.get("KVC_QA_KONLY", "0"))',
    'QA_KEEP = float(os.environ.get("KVC_QA_KEEP", "0"))   # >0: keep fraction for plain (QA) items only\n'
    'QA_KONLY = int(os.environ.get("KVC_QA_KONLY", "0"))')
rep('            keep0 = DENS_KEEP if (DENS_KEEP > 0 and self._fact_sparse(ids)) else KEEP\n',
    '            keep0 = DENS_KEEP if (DENS_KEEP > 0 and self._fact_sparse(ids)) else KEEP\n'
    '            if QA_KEEP > 0 and sforce is None and precise is None and not dense_list and self._rw_kind != "list" \\\n'
    '                    and word_weights is None and not self._cwe_list:\n'
    '                keep0 = QA_KEEP\n')
open(p, "w").write(s)
print("patched v59")
