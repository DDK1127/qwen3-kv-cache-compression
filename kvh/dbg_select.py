"""Check whether SnapKV-style selection keeps the needle tokens. usage: python -m kvh.dbg_select IDX"""
import sys, math, torch
import torch.nn.functional as F
from kvh import core

i = int(sys.argv[1]) if len(sys.argv) > 1 else 6
s = core.load_jsonl("data/quick.jsonl")[i]
model, tok = core.load_model()


class Dummy:
    query_window = 64


ids = core.build_ids(tok, s)[:, :-1]
kv, queries, _ = core.prefill(model, Dummy(), ids)
T = ids.shape[1]
ans = s["answer"][0]
# locate answer tokens in the prompt
toks = ids[0].tolist()
a_ids = tok(ans, add_special_tokens=False).input_ids
pos = [p for p in range(T - len(a_ids)) if toks[p:p + len(a_ids)] == a_ids]
if not pos:
    a_ids = tok(" " + ans, add_special_tokens=False).input_ids
    pos = [p for p in range(T - len(a_ids)) if toks[p:p + len(a_ids)] == a_ids]
print("task", s["task"], "T", T, "answer", ans, "needle pos", pos, "len", len(a_ids))
if not pos:
    sys.exit()
nd = torch.arange(pos[0], pos[0] + len(a_ids), device="cuda")
for B in (64, 256, 1024):
    rows = []
    for li, (k, v) in enumerate(kv):
        q = queries[li][0].reshape(8, -1, 128).float()
        logit = torch.einsum("hqd,htd->hqt", q, k[0].float()) / math.sqrt(128)
        a = logit.softmax(-1).mean(1)  # [8,T]
        a = F.max_pool1d(a[:, None], 7, 1, 3)[:, 0]
        idx = a.topk(B, -1).indices
        cov = torch.isin(nd, idx[h]).float().mean().item() if False else \
            [torch.isin(nd, idx[h]).float().mean().item() for h in range(8)]
        rows.append(cov)
    covt = torch.tensor(rows)
    print(f"B={B}: mean needle coverage {covt.mean():.2f}; layers with all heads full coverage "
          f"{(covt.min(1).values == 1).sum().item()}/36; any-head full {(covt.max(1).values == 1).sum().item()}/36")
    print("  per-layer mean:", " ".join(f"{x:.1f}" for x in covt.mean(1).tolist()))
