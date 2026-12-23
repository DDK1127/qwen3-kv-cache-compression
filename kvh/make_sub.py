"""Freeze an env-configured experimental compressor into a self-contained submission directory.
  python -m kvh.make_sub subs/v8h subs/sub3 KVC_KEEP=0.25 KVC_STEPS=runs/steps_mid.pt
- every os.environ.get("KVC_*", default) -> literal (given value or default); no environ reads remain
- KVC_STEPS (.pt [L,2]) -> embedded literal table
- local-only code removed: on-disk KVzip score cache, cross-config shared cache, forced-failure test switch
- copies assets.pt; prints md5 of both files
"""
import hashlib
import os
import re
import shutil
import sys

import torch


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    cfg = dict(a.split("=", 1) for a in sys.argv[3:])
    s = open(os.path.join(src, "compress.py")).read()

    # 1. steps table -> literal
    steps_file = cfg.pop("KVC_STEPS", "")
    lit = "None"
    if steps_file:
        st = torch.load(steps_file, map_location="cpu").float()
        lit = "[" + ", ".join(f"({float(a)!r}, {float(b)!r})" for a, b in st.tolist()) + "]"
    s, n = re.subn(r'STEPS_FILE = os\.environ\.get\("KVC_STEPS", ""\)[^\n]*', f"STEPS = {lit}   # per-layer (key step, value step)", s)
    assert n == 1
    old = '''        if STEPS_FILE:
            st = torch.load(STEPS_FILE, map_location="cpu").float()
            assert st.shape == (L, 2), st.shape
            self.steps = [(float(st[l, 0]), float(st[l, 1])) for l in range(L)]
        else:
            self.steps = [(DK, DV)] * L
'''
    assert s.count(old) == 1
    s = s.replace(old, '''        self.steps = list(STEPS) if STEPS else [(DK, DV)] * L
        assert len(self.steps) == L
''')

    # 1b. per-head steps table -> literal (only in subs that support it)
    stepsh_file = cfg.pop("KVC_STEPSH", "")
    if 'STEPSH_FILE = os.environ.get("KVC_STEPSH", "")' in s:
        lit_h = "None"
        if stepsh_file:
            sh = torch.load(stepsh_file, map_location="cpu").float()
            lit_h = repr([[[float(x) for x in row] for row in lay] for lay in sh.tolist()])
        s, n = re.subn(r'STEPSH_FILE = os\.environ\.get\("KVC_STEPSH", ""\)[^\n]*', lambda m: f"STEPSH = {lit_h}   # per-(layer, K/V, head) steps", s)
        assert n == 1
        old_h = """        if STEPSH_FILE:
            self.sth = torch.load(STEPSH_FILE, map_location="cpu").float().cuda()"""
        assert s.count(old_h) == 1
        s = s.replace(old_h, """        if STEPSH:
            self.sth = torch.tensor(STEPSH, dtype=torch.float32).cuda()""")
    else:
        assert not stepsh_file, "KVC_STEPSH given but sub has no per-head support"

    # 2. remaining env reads -> literals
    def lit_of(m):
        conv, key, default = m.group(1), m.group(2), m.group(3)
        val = cfg.pop(key, default)
        if conv == "float":
            return repr(float(val))
        if conv == "int":
            return repr(int(val))
        return repr(val)
    s = re.sub(r'(float|int)\(os\.environ\.get\("(KVC_\w+)", "([^"]*)"\)\)', lit_of, s)
    s = re.sub(r'()os\.environ\.get\("(KVC_TEST_FAIL)", "([^"]*)"\)', lambda m: '""', s)
    def str_lit(m):   # remaining string-valued switches (e.g. KVC_STEPS2) must be unused in a frozen submission
        key, default = m.group(1), m.group(2)
        val = cfg.pop(key, default)
        if key in ("KVC_GRADE",):   # plain string settings (not file paths) are frozen as literals
            return repr(val)
        assert val == "", f"{key}={val!r}: file-valued config cannot be frozen into compress.py (embed it first)"
        return '""'
    s = re.sub(r'os\.environ\.get\("(KVC_\w+)", "([^"]*)"\)', str_lit, s)
    assert not cfg, f"unused config keys: {cfg}"

    # 2b. marked local-only blocks: "# LOCAL-CACHE-BEGIN <frozen line>" ... "# LOCAL-CACHE-END" -> <frozen line>
    s = re.sub(r"( *)# LOCAL-CACHE-BEGIN ([^\n]*)\n.*?# LOCAL-CACHE-END\n", lambda m: m.group(1) + m.group(2) + "\n", s, flags=re.S)
    # 3. strip local-only scoring cache paths
    old = s[s.index('            cache = info.get("_cache")'):s.index('        if KEEP < 1.0 and score is not None:')]
    s = s.replace(old, '            score = self._guarded_scores(kv, ids, t_start)\n')
    s = s.replace("import hashlib\n", "")
    assert "environ" not in s and "hashlib" not in s and "info.get(\"_cache\")" not in s and "TEST_FAIL = \"\"" in s, "local-only code left"

    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(dst):
        p = os.path.join(dst, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    open(os.path.join(dst, "compress.py"), "w").write(s)
    shutil.copy(os.path.join(src, "assets.pt"), os.path.join(dst, "assets.pt"))
    print("frozen config:", re.findall(r"^(\w+) = ([^\n#]+)", s, re.M)[:20])
    for f in ("compress.py", "assets.pt"):
        print(f, md5(os.path.join(dst, f)))


if __name__ == "__main__":
    main()
