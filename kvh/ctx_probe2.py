"""Lossless-coding headroom of the current stream coder (no generation). Wraps mod.encode and, per call, records:
actual rANS bytes, per-stream empirical entropy (ideal static model, no table cost) and the empirical conditional
entropy given the magnitude bucket of the previous symbol in the same stream (|d| 0 / 1 / 2-3 / >=4) -> what a simple
context model could reach. usage: python ctx_probe.py SUB DATA TASKS N_PER_TASK KEY=VAL..."""
import sys, collections, math
import torch
from kvh import core
from kvh.sweep import load_mod

sub, data, tasks, nper = sys.argv[1], sys.argv[2], set(sys.argv[3].split(",")), int(sys.argv[4])
env = dict(kv.split("=", 1) for kv in sys.argv[5:])
mod = load_mod(sub, env)
orig_encode = mod.encode
st = collections.Counter()


def ent(h):   # h [..., A] counts -> total bits under the empirical distribution of each row
    n = h.sum(-1, keepdim=True).clamp_min(1)
    p = h / n
    return float(-(h * torch.log2(p.clamp_min(1e-30))).sum())


def wrapped(q, n):
    e = orig_encode(q, n)
    S, N = q.shape
    q64 = q.to(torch.int64)
    valid = torch.arange(N, device=q.device)[None, :] < n.to(torch.int64)[:, None]
    center = e["c"].to(torch.int64).to(q.device)
    d = torch.where(valid, q64 - center[:, None], torch.zeros_like(q64)).clamp(-64, 64)
    A = 129
    sym = d + 64
    h = torch.zeros(S, A, device=q.device).scatter_add_(1, torch.where(valid, sym, torch.zeros_like(sym)), valid.float())
    st["streams"] += S
    st["symbols"] += int(n.sum())
    st["actual_bytes"] += int(e["data"].numel()) + int(e["esc"].numel()) * 4
    st["hdr_bytes"] += sum(int(e[k].numel()) * e[k].element_size() for k in ("c", "b", "plus", "K", "len", "z", "y"))
    st["H_stream_bits"] += ent(h)
    prev = torch.cat([torch.zeros(S, 1, dtype=torch.int64, device=q.device), d[:, :-1].abs()], 1)
    b = torch.bucketize(prev, torch.tensor([1, 2, 4], device=q.device))            # 0 | 1 | 2-3 | >=4
    hc = torch.zeros(S, 4, A, device=q.device).view(S, 4 * A).scatter_add_(
        1, torch.where(valid, b * A + sym, torch.zeros_like(sym)), valid.float()).view(S, 4, A)
    st["H_ctx_bits"] += ent(hc)
    return e


mod.encode = wrapped
model, tok = core.load_model()
comp = mod.KVCompressor(model, tok)
seen = collections.Counter()
for i, s in enumerate(core.load_jsonl(data)):
    if s["task"] not in tasks or seen[s["task"]] >= nper:
        continue
    seen[s["task"]] += 1
    before = dict(st)
    pre_ids, feed = core.build_parts(tok, s)
    kv, queries, _ = core.prefill(model, comp, pre_ids)
    info = {"input_ids": pre_ids, "context_length": pre_ids.shape[1], "query_window": queries[0].shape[2], "_cache": {}}
    obj = comp.compress(kv, queries, info)
    tot = int(obj["pk"].numel()) if isinstance(obj, dict) and "pk" in obj else -1
    d = {k: st[k] - before.get(k, 0) for k in st}
    print("%3d %-22s T=%5d blob %8d B | rANS %8d (%.1f%%) hdr %6d | ideal-static %8d (%.1f%% of rANS) | ctx-model %8d (%.1f%%)" % (
        i, s["task"], pre_ids.shape[1], tot, d["actual_bytes"], 100 * d["actual_bytes"] / max(1, tot), d["hdr_bytes"],
        d["H_stream_bits"] / 8, 100 * d["H_stream_bits"] / 8 / max(1, d["actual_bytes"]),
        d["H_ctx_bits"] / 8, 100 * d["H_ctx_bits"] / 8 / max(1, d["actual_bytes"])), flush=True)
    del kv, queries, obj
    torch.cuda.empty_cache()
print("TOTAL rANS %d  ideal-static %.1f%%  ctx-model %.1f%%" % (st["actual_bytes"], 100 * st["H_stream_bits"] / 8 / st["actual_bytes"], 100 * st["H_ctx_bits"] / 8 / st["actual_bytes"]))
