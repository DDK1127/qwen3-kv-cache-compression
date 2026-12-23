"""Query energy seen by each key PCA component: w[l,h,d] = t_d^T E[u u^T] t_d, u = RoPE(t-s)-rotated query (pre-RoPE frame).
Uses calib questions + 24 greedy answer tokens (offline calibration only). Output runs/qenergy_w.pt [36,8,128]."""
import torch
from transformers import DynamicCache
from kvh import core
torch.manual_seed(0)
model, tok = core.load_model()
L = len(model.model.layers)
C = torch.zeros(L, 8, 128, 128, device="cuda", dtype=torch.float64)
rot = model.model.rotary_emb
st = {"on": False}
def rot_half(x):
    return torch.cat((-x[..., 64:], x[..., :64]), -1)
def mk(li):
    def hk(mod, args, kw):
        if not st["on"]:
            return
        hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
        q = mod.q_norm(mod.q_proj(hs).view(*hs.shape[:-1], -1, 128))[0].float().transpose(0, 1)   # [32,n,128]
        n = q.shape[1]
        t = st["t"] + torch.arange(n, device="cuda")
        s = (torch.rand(n, 32, device="cuda") * st["T"]).long()
        d = (t[:, None] - s).clamp_min(0).view(1, -1)
        cos, sin = rot(q[:1], d)                                          # [1, n*32, 128]
        qe = q[:, :, None, :].expand(32, n, 32, 128).reshape(32, n * 32, 128)
        u = qe * cos.float() + rot_half(qe) * sin.float()
        u = u.view(8, 4 * n * 32, 128).double()
        C[li] += torch.einsum("hne,hnf->hef", u, u)
    return hk
hooks = [layer.self_attn.register_forward_pre_hook(mk(li), with_kwargs=True) for li, layer in enumerate(model.model.layers)]
with torch.no_grad():
    for si, smp in enumerate(core.load_jsonl("data/calib.jsonl")):
        pre, feed = core.build_parts(tok, smp)
        T = pre.shape[1]
        cache = DynamicCache()
        st["on"] = False
        out = model(pre, past_key_values=cache, use_cache=True)
        st.update(on=True, T=T, t=T)
        ids = torch.tensor([feed], device="cuda")
        out = model(ids, past_key_values=cache, use_cache=True)
        pos = T + ids.shape[1]
        nxt = out.logits[0, -1].argmax()
        for _ in range(24):
            st["t"] = pos
            out = model(nxt.view(1, 1), past_key_values=cache, use_cache=True)
            pos += 1
            nxt = out.logits[0, -1].argmax()
        print(si, smp["task"], T, flush=True)
        del cache, out
        torch.cuda.empty_cache()
for h in hooks:
    h.remove()
a = torch.load("subs/v30/assets.pt", map_location="cuda", weights_only=True)
Tk = a["k"]["T"].double()                                                  # [L,8,d,e]
w = torch.einsum("lhde,lhef,lhdf->lhd", Tk, C, Tk)
torch.save(w.float().cpu(), "runs/qenergy_w.pt")
r = w / w.mean(-1, keepdim=True)
gm = r.clamp_min(1e-12).log2().mean(-1)
print("per (layer,head): 0.5*log2(AM/GM) bits/dim  mean %.3f  median %.3f  max %.3f" % ((-0.5 * gm).mean(), (-0.5 * gm).median(), (-0.5 * gm).max()))
