"""v53 = v52 + KVC_NEEDLE_H: needle spans (forced struct spans after the head) are kept only in the fraction h of
(layer, kv-head) rows whose mean KVzip score on those spans is highest (copy / retrieval heads for this item); the
other rows drop them (they go into the compensation like any dropped entry). The keep budget counts the forced
entries actually kept; the rest budget is unchanged."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)


rep('TPL_REST = int(os.environ.get("KVC_TPL_REST", "0"))',
    'NEEDLE_H = float(os.environ.get("KVC_NEEDLE_H", "0"))   # >0: needle spans kept only in this fraction of (layer, kv-head) rows\n'
    'TPL_REST = int(os.environ.get("KVC_TPL_REST", "0"))')

rep("                sc[:, :, sforce] = float(\"inf\")\n                nf = float(sforce.sum())\n",
    "                nmask, selr = None, None\n"
    "                if NEEDLE_H > 0 and not dense_list:\n"
    "                    nmask = sforce.clone()\n"
    "                    nmask[:STRUCT_HEAD] = False\n"
    "                    if STRUCT_TAIL > 0:\n"
    "                        nmask[-STRUCT_TAIL:] = False\n"
    "                    if int(nmask.sum()) == 0:\n"
    "                        nmask = None\n"
    "                if nmask is not None:\n"
    "                    imp = sc[:, :, nmask].float().mean(-1).flatten()           # row importance on the needle spans\n"
    "                    selr = torch.zeros(imp.numel(), dtype=torch.bool, device=sc.device)\n"
    "                    selr[imp.topk(max(1, int(round(NEEDLE_H * imp.numel())))).indices] = True\n"
    "                    selr = selr.view(sc.shape[0], sc.shape[1])\n"
    "                sc[:, :, sforce] = float(\"inf\")\n"
    "                if nmask is not None:\n"
    "                    sub = sc[:, :, nmask]\n"
    "                    sub[~selr] = float(\"-inf\")\n"
    "                    sc[:, :, nmask] = sub\n"
    "                nf = float(sforce.sum())\n"
    "                nf_eff = float((sc == float(\"inf\")).sum()) / (sc.shape[0] * sc.shape[1]) if nmask is not None else nf\n")

rep("                keep_frac, lo_frac = min(keep_frac, (nf + rest * (M - nf)) / M), 0.0\n",
    "                keep_frac, lo_frac = min(keep_frac, (nf_eff + rest * (M - nf)) / M), 0.0\n")
rep("                        keep_frac = min(keep_frac, (nf + td - float(sforce[:td].sum())) / M)\n",
    "                        keep_frac = min(keep_frac, (nf_eff + td - float(sforce[:td].sum())) / M)\n")
rep("                        keep_frac = min(0.95, (td + float(sforce[td:].sum())) / M)\n",
    "                        keep_frac = min(0.95, float((sc == float(\"inf\")).sum()) / sc.numel())\n")

open(p, "w").write(s)
print("patched v53")
