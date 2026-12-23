"""Local replica of the hackathon evaluation pipeline (best guess of the official one)."""
import io, os, json, time, random, importlib.util
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

MODEL = os.environ.get("KVH_MODEL", "Qwen/Qwen3-8B")
N_LAYERS, N_KV, HEAD_DIM = 36, 8, 128

# ---------------------------------------------------------------- attention with optional per-head mask
HEAD_MASKS = {}  # layer_idx -> bool [1, 8, L]


def kvh_attention(module, query, key, value, attention_mask, **kw):
    m = HEAD_MASKS.get(module.layer_idx)
    if m is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
    extra = key.shape[2] - m.shape[-1]
    full = torch.cat([m, m.new_ones(m.shape[0], m.shape[1], extra)], -1)
    full = full.repeat_interleave(module.num_key_value_groups, dim=1)[:, :, None, :]
    full = full.expand(-1, -1, query.shape[2], -1)
    kw.pop("is_causal", None)
    return sdpa_attention_forward(module, query, key, value, full, is_causal=False, **kw)


AttentionInterface.register("kvh", kvh_attention)
AttentionMaskInterface.register("kvh", sdpa_mask)


def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="kvh")
    model.eval()
    return model, tok


def load_submission(sub_dir, model, tok):
    spec = importlib.util.spec_from_file_location("compress", os.path.join(sub_dir, "compress.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seed_all(0)
    return mod.KVCompressor(model, tok)


QMODE = os.environ.get("KVH_QMODE", "after")   # after: question fed after decompress (kvpress style); before: in prompt


def build_parts(tok, sample, qmode=None):
    """Returns (pre_ids [1,T] cuda, feed_ids list[int]).
    pre_ids are prefilled & compressed; feed_ids are fed one by one after decompress, then greedy generation."""
    qmode = qmode or QMODE
    if qmode == "before" and os.environ.get("KVH_ALLOW_BEFORE") != "1":
        raise RuntimeError("question-in-prompt mode is disabled: the official grader compresses the context "
                           "without the question (set KVH_ALLOW_BEFORE=1 only for historical comparisons)")
    if qmode not in ("before", "after"):
        raise ValueError(qmode)
    if qmode == "before":
        ids = build_ids(tok, sample)
        return ids[:, :-1], [int(ids[0, -1])]
    content = sample["context"].rstrip() + "\n\n" + sample["question"].strip()
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    cut = text.index(sample["context"].rstrip()) + len(sample["context"].rstrip())
    pre = tok(text[:cut], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    feed = tok(text[cut:], add_special_tokens=False).input_ids
    return pre, feed


def build_ids(tok, sample):
    content = sample["context"].rstrip() + "\n\n" + sample["question"].strip()
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()


# ---------------------------------------------------------------- prefill + compress
@torch.no_grad()
def prefill(model, comp, ids):
    """Returns kv list, last-W queries, last-token logits. Calls observe_prefill if defined."""
    W = getattr(comp, "query_window", 64)
    T = ids.shape[1]
    W = T if (W is None or W <= 0) else min(W, T)
    observe = getattr(comp, "observe_prefill", None)
    queries = [None] * N_LAYERS
    hooks = []

    def make_hook(li):
        def hook(mod, args, kwargs):
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            cos, sin = kwargs["position_embeddings"]
            shp = (*hs.shape[:-1], -1, HEAD_DIM)
            q = mod.q_norm(mod.q_proj(hs).view(shp)).transpose(1, 2)
            if observe is not None:
                k = mod.k_norm(mod.k_proj(hs).view(shp)).transpose(1, 2)
                v = mod.v_proj(hs).view(shp).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                queries[li] = q[:, :, -W:].clone()
                observe(li, hs.clone(), q.clone(), k.clone(), v.clone())
                del k, v
            else:
                q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
                queries[li] = q[:, :, -W:].clone()
            del q
        return hook

    for li, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(make_hook(li), with_kwargs=True))
    try:
        cache = DynamicCache()
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    kv = [(l.keys, l.values) for l in out.past_key_values.layers]
    return kv, queries, out.logits[0, -1].float()


def _materialize(o):
    if isinstance(o, torch.Tensor):
        return o.clone() if o.untyped_storage().nbytes() != o.numel() * o.element_size() else o
    if isinstance(o, list):
        return [_materialize(x) for x in o]
    if isinstance(o, tuple):
        return tuple(_materialize(x) for x in o)
    if isinstance(o, dict):
        return {k: _materialize(v) for k, v in o.items()}
    return o


def serialize(obj):
    buf = io.BytesIO()
    torch.save(_materialize(obj), buf)
    return buf.getvalue()


def check_hooks(model):
    for m in model.modules():
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks:
            raise RuntimeError("leftover hook on model")


# ---------------------------------------------------------------- decompress + generate
EOS_IDS = None


@torch.no_grad()
def generate(model, tok, restored, seq_len, first_input, max_new_tokens):
    """first_input: int or list of ints fed (one per step, positions seq_len, seq_len+1, ...) before generation."""
    """restored: list of (k, v) or (k, v, mask). first_input: token id to feed at position seq_len,
    or None in 'prefill' mode where first_token was decided from full-KV logits (handled by caller)."""
    global EOS_IDS
    if EOS_IDS is None:
        EOS_IDS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id,
                   tok.convert_tokens_to_ids("<|endoftext|>")}
    assert len(restored) == N_LAYERS, f"need {N_LAYERS} layers, got {len(restored)}"
    cache = DynamicCache()
    HEAD_MASKS.clear()
    for i, item in enumerate(restored):
        k, v = item[0], item[1]
        assert k.dim() == 4 and k.shape[:2] == (1, N_KV) and k.shape[3] == HEAD_DIM, k.shape
        assert v.shape == k.shape, (k.shape, v.shape)
        assert 1 <= k.shape[2] <= seq_len, (i, k.shape, seq_len)
        cache.update(k.to("cuda", torch.bfloat16).contiguous(), v.to("cuda", torch.bfloat16).contiguous(), i)
        if len(item) == 3 and item[2] is not None:
            m = item[2].to("cuda", torch.bool)
            assert m.shape == (1, N_KV, k.shape[2]), m.shape
            HEAD_MASKS[i] = m
    feed = list(first_input) if isinstance(first_input, (list, tuple)) else [first_input]
    out_ids, pos = [], seq_len
    try:
        for t in feed[:-1]:   # question / template tokens (not generated)
            model(input_ids=torch.tensor([[t]], device="cuda"), position_ids=torch.tensor([[pos]], device="cuda"),
                  cache_position=torch.tensor([pos], device="cuda"), past_key_values=cache, use_cache=True)
            pos += 1
        inp = feed[-1]
        for _ in range(max_new_tokens):
            o = model(input_ids=torch.tensor([[inp]], device="cuda"),
                      position_ids=torch.tensor([[pos]], device="cuda"),
                      cache_position=torch.tensor([pos], device="cuda"),
                      past_key_values=cache, use_cache=True)
            nxt = int(o.logits[0, -1].argmax())
            if nxt in EOS_IDS:
                break
            out_ids.append(nxt)
            inp, pos = nxt, pos + 1
    finally:
        HEAD_MASKS.clear()
    return out_ids


# ---------------------------------------------------------------- scoring (RULER style)
def score(pred, answers, task):
    p = pred.lower()
    hits = [1.0 if a.lower() in p else 0.0 for a in answers]
    if task.startswith("qa"):
        return max(hits)
    return sum(hits) / len(hits)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]
