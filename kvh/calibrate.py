"""Calibration for transform coding (assets.pt). Uses ONLY generic text (wikitext-2 train), never RULER/test data.
Per layer l, kv-head h:
  keys   (pre-RoPE): weighted by RoPE-pair query energy  -> x' = sqrt(w) * k_pre
  values           : weighted by o_proj metric M = sum_g Wo_g^T Wo_g -> x' = M^{1/2} v
  PCA of x' (centred): T = U^T A  (forward), Tinv = A^{-1} U, mu (in x' space), sigma per component.
Writes runs/assets_tc.pt  (fp16 transforms)
usage: python -m kvh.calibrate N_PROMPTS TOKENS_PER_PROMPT
"""
import sys, torch
from datasets import load_dataset
from transformers import DynamicCache
from kvh import core

NP = int(sys.argv[1]) if len(sys.argv) > 1 else 12
TP = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
L, H, D = 36, 8, 128
model, tok = core.load_model()

text = "\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
all_ids = tok(text, add_special_tokens=False).input_ids
questions = ["What is the main topic of the text above?", "List three people mentioned in the text.",
             "In which year did the earliest event described happen?", "Summarize the last paragraph in one sentence."]

# value metric from o_proj (fixed model weights)
Avs, Avinv = [], []
with torch.no_grad():
    for layer in model.model.layers:
        Wo = layer.self_attn.o_proj.weight.float()           # [4096, 32*128]
        A, Ai = [], []
        for h in range(H):
            M = torch.zeros(D, D, device="cuda")
            for g in range(4):
                c = (h * 4 + g) * D
                W = Wo[:, c:c + D]
                M += W.T @ W
            ev, U = torch.linalg.eigh(M)
            ev = ev.clamp_min(ev.max() * 1e-6)
            A.append(U @ torch.diag(ev.sqrt()) @ U.T); Ai.append(U @ torch.diag(ev.rsqrt()) @ U.T)
        Avs.append(torch.stack(A)); Avinv.append(torch.stack(Ai))
Av = torch.stack(Avs); Avi = torch.stack(Avinv)              # [L,H,D,D]

S = {"k": torch.zeros(L, H, D, D, device="cuda"), "v": torch.zeros(L, H, D, D, device="cuda")}
m1 = {"k": torch.zeros(L, H, D, device="cuda"), "v": torch.zeros(L, H, D, device="cuda")}
qe = torch.zeros(L, H, D, device="cuda")
cnt = 0
pre_k, pre_q = [None] * L, [None] * L
hooks = []
for li, layer in enumerate(model.model.layers):
    def hk(mod, args, kw, li=li):
        hs = kw["hidden_states"]
        pre_k[li] = mod.k_norm(mod.k_proj(hs).view(*hs.shape[:-1], -1, D))[0].float()   # [T,8,128]
        q = mod.q_norm(mod.q_proj(hs).view(*hs.shape[:-1], -1, D))[0].float()           # [T,32,128]
        pre_q[li] = (q ** 2).mean(0).view(H, 4, D).mean(1)                              # [8,128]
    hooks.append(layer.self_attn.register_forward_pre_hook(hk, with_kwargs=True))
try:
    for p in range(NP):
        chunk = all_ids[p * TP:(p + 1) * TP]
        content = tok.decode(chunk) + "\n\n" + questions[p % len(questions)]
        ids = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                      enable_thinking=False, return_tensors="pt").cuda()
        with torch.no_grad():
            out = model(input_ids=ids, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
        for li in range(L):
            vals = out.past_key_values.layers[li].values[0].float()                    # [8,T,128]
            kp = pre_k[li].transpose(0, 1)                                              # [8,T,128]
            qe[li] += pre_q[li]
            for kind, x in (("k", kp), ("v", vals)):
                x = x[:, 3:]   # skip fixed chat prefix (handled separately)
                S[kind][li] += torch.einsum("htd,hte->hde", x, x); m1[kind][li] += x.sum(1)
        cnt += ids.shape[1] - 3
        print("calib prompt", p, ids.shape[1], flush=True)
        del out; torch.cuda.empty_cache()
finally:
    for h in hooks:
        h.remove()

qe /= NP
w = (qe[..., :64] + qe[..., 64:]) / 2                     # RoPE-pair energy (rotation invariant)
w = torch.cat([w, w], -1)                                 # [L,H,128]
Ak = torch.diag_embed(w.sqrt()); Aki = torch.diag_embed(w.rsqrt())
out = {}
for kind, A, Ai in (("k", Ak, Aki), ("v", Av, Avi)):
    mu = m1[kind] / cnt
    C = S[kind] / cnt - torch.einsum("lhd,lhe->lhde", mu, mu)
    Cw = A @ C @ A.transpose(-1, -2)                      # covariance in weighted space
    ev, U = torch.linalg.eigh(Cw)
    ev, U = ev.flip(-1), U.flip(-1)                       # descending
    T = U.transpose(-1, -2) @ A                           # forward: z = T (x - mu)
    Ti = Ai @ U                                           # inverse: x = Ti z + mu
    out[kind] = {"T": T.half().cpu(), "Ti": Ti.half().cpu(), "mu": mu.float().cpu(),
                 "sigma": ev.clamp_min(0).sqrt().float().cpu()}
    print(kind, "sigma (layer 20 head 0) top/10th/64th/last:",
          [round(x, 4) for x in out[kind]["sigma"][20, 0, [0, 9, 63, 127]].tolist()])
torch.save(out, "runs/assets_tc.pt")
print("saved runs/assets_tc.pt")
