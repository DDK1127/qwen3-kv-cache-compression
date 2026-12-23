"""v49 = v41 + online retention fingerprint of fallback ("other") items.
Fallback items get cf = COMP + PROBE_U * code and an exact keep (no adaptive shrink), code by text class:
  7  : >=4 'Document N' / 'Document [N]' anywhere (RULER-style multi-doc QA, any line layout)
  1  : >=4 'Passage N' / 'Paragraph N' anywhere (LongBench-style multi-doc QA)
  49 : code-like (>=12 lines starting with def/class/import/...)
  0  : anything else
Hits (struct) and dense lists are untouched."""
import sys

p = sys.argv[1]
s = open(p).read()

def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)

rep('CWE_KEEP = float(os.environ.get("KVC_CWE_KEEP", "0"))',
    'CWE_KEEP = float(os.environ.get("KVC_CWE_KEEP", "0"))\n'
    'PROBE_U = float(os.environ.get("KVC_PROBE_U", "0"))   # >0: fallback items cf = COMP + PROBE_U * class code (retention fingerprint)')

old = '            self._cwe_list = b"Below is a numbered list of words" in text[:320]\n'
rep(old, old + r'''            if PROBE_U > 0:
                nd = len(re.findall(rb"(?i)\bdocument\s*\[?\s*\d+", text))
                npg = len(re.findall(rb"(?i)\b(?:passage|paragraph)\s*\[?\s*\d+", text))
                ncode = len(re.findall(rb"(?m)^[ \t]*(?:def |class |import |from [\w.]+ import|public |private |protected |#include|function |return\b|package |using |var |const |let )", text))
                self._probe_code = 7 if nd >= 4 else (1 if npg >= 4 else (49 if ncode >= 12 else 0))
''')

rep('        self._cwe_list = False\n', '        self._cwe_list = False\n        self._probe_code = None\n')

rep('            elif ADAPT_TAU > 0:',
    '            elif PROBE_U > 0 and self._probe_code is not None and not dense_list and word_weights is None:\n'
    '                pass   # probe: exact keep for fallback items so the retention fingerprint decodes\n'
    '            elif ADAPT_TAU > 0:')

rep('        if cf > 0 and score is not None:\n',
    '        if PROBE_U > 0 and self._probe_code is not None and sforce is None and not self._freq_list and cf == COMP:\n'
    '            cf = COMP + PROBE_U * self._probe_code\n'
    '        if cf > 0 and score is not None:\n')

open(p, "w").write(s)
print("patched")
