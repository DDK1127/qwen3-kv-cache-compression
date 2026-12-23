import torch
torch.Tensor.cuda = lambda self, *a, **k: self
from transformers import AutoTokenizer
from kvh import core
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
s = core.load_jsonl("data/quick.jsonl")[1]
pre, feed = core.build_parts(tok, s, "after")
print("pre len", pre.shape[1], "tail:", repr(tok.decode(pre[0, -12:])))
print("feed:", repr(tok.decode(feed)))
full = core.build_ids(tok, s)[0].tolist()
print("joint tokenization identical:", pre[0].tolist() + feed == full)
