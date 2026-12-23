"""Pre-submission check emulating the official grader as closely as we can.
usage: python -m kvh.precheck SUB_DIR [mem_gb=31]
"""
import ast, io, os, sys, time, py_compile, importlib.util
import torch

SUB = sys.argv[1]
MEM_GB = float(sys.argv[2]) if len(sys.argv) > 2 else 31.0
ALLOWED = {"torch", "triton", "transformers", "tokenizers", "safetensors", "accelerate", "huggingface_hub", "numpy"}
ok = True


def fail(msg):
    global ok
    ok = False
    print("  ❌", msg)


def good(msg):
    print("  ✅", msg)


# ---------------------------------------------------------------- 1. upload checks
print("[1] upload checks")
files = sorted(f for f in os.listdir(SUB) if not f.startswith("__pycache__"))
if files not in (["compress.py"], ["assets.pt", "compress.py"]):
    fail(f"files must be compress.py (+assets.pt), got {files}")
else:
    good(f"files {files}")
path = os.path.join(SUB, "compress.py")
raw = open(path, "rb").read()
good(f"compress.py size {len(raw)} B") if len(raw) <= 1 << 20 else fail("compress.py > 1 MiB")
if "assets.pt" in files:
    sz = os.path.getsize(os.path.join(SUB, "assets.pt"))
    good(f"assets.pt {sz / 2**20:.1f} MiB") if sz <= 100 * 2**20 else fail("assets.pt > 100 MiB")
try:
    src = raw.decode("utf-8"); good("utf-8")
except UnicodeDecodeError:
    fail("not utf-8"); src = raw.decode("utf-8", "replace")
tree = ast.parse(src)
stdlib = set(sys.stdlib_module_names)
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for a in node.names:
            top = a.name.split(".")[0]
            if top not in ALLOWED and top not in stdlib:
                fail(f"import {a.name} not allowed")
    elif isinstance(node, ast.ImportFrom):
        if node.level and node.level > 0:
            fail(f"relative import at line {node.lineno}")
        elif node.module.split(".")[0] not in ALLOWED and node.module.split(".")[0] not in stdlib:
            fail(f"from {node.module} not allowed")
    elif isinstance(node, ast.Call):
        f = node.func
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
        if name in ("__import__", "import_module"):
            fail(f"dynamic import at line {node.lineno}")
if not any(isinstance(n, ast.ClassDef) and n.name == "KVCompressor" for n in tree.body):
    fail("no top-level class KVCompressor")
else:
    good("KVCompressor defined; imports OK" if ok else "KVCompressor defined")

# ---------------------------------------------------------------- 2. syntax
print("[2] syntax (python %s)" % sys.version.split()[0])
try:
    py_compile.compile(path, doraise=True, cfile="/tmp/_kvh_precheck.pyc"); good("py_compile OK")
except py_compile.PyCompileError as e:
    fail(str(e))

# ---------------------------------------------------------------- 3. runtime under memory cap
from kvh import core
print(f"[3] runtime, GPU memory capped to {MEM_GB} GB")
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, MEM_GB * 2**30 / total))
model, tok = core.load_model()
comp = core.load_submission(SUB, model, tok)
try:
    core.check_hooks(model); good("no hooks after __init__")
except RuntimeError as e:
    fail(f"__init__: {e}")
ptrs = {p.data_ptr() for p in model.parameters()}


def scan(o, depth=0):
    if depth > 4:
        return False
    if isinstance(o, torch.Tensor):
        return o.data_ptr() in ptrs or (o.untyped_storage().data_ptr() in ptrs)
    if isinstance(o, (list, tuple)):
        return any(scan(x, depth + 1) for x in o)
    if isinstance(o, dict):
        return any(scan(x, depth + 1) for x in o.values())
    return False


bad = [k for k, v in vars(comp).items() if k != "model" and scan(v)]
fail(f"self holds weight refs: {bad}") if bad else good("no weight references in self (besides self.model)")

samples = core.load_jsonl("data/dev.jsonl") + core.load_jsonl("data/quick.jsonl")
samples.sort(key=lambda s: s["n_tokens"])
MAXTOK = int(os.environ.get("KVH_PRECHECK_MAXTOK", "0"))   # smoke runs on a shared GPU: skip long samples
if MAXTOK:
    samples = [x for x in samples if x["n_tokens"] <= MAXTOK]
picks = [samples[0], samples[len(samples) // 2], samples[-1]]


class Poison(Exception):
    pass


def poison_hook(*a, **k):
    raise Poison("model used inside decompress()")


for s in picks:
    pre, feed = core.build_parts(tok, s)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    try:
        kv, queries, _ = core.prefill(model, comp, pre)
        info = {"input_ids": pre, "context_length": pre.shape[1], "query_window": queries[0].shape[2]}
        obj = comp.compress(kv, queries, info)
        core.check_hooks(model)
        blob = core.serialize(obj)
        orig = sum(k.numel() * k.element_size() * 2 for k, _ in kv)
        if len(blob) > 2 * orig:
            fail("serialized > 2x original")
        del kv, queries, obj
        try:
            o2 = torch.load(io.BytesIO(blob), weights_only=True); good("torch.load(weights_only=True) OK")
        except Exception as e:
            print("  ⚠️  weights_only=True load fails (official may use weights_only=False):", type(e).__name__, str(e)[:120])
            o2 = torch.load(io.BytesIO(blob), weights_only=False)
        hs = [m.register_forward_pre_hook(poison_hook) for m in model.modules()]
        try:
            restored = comp.decompress(o2)
        finally:
            for h in hs:
                h.remove()
        core.check_hooks(model)
        out = core.generate(model, tok, restored, pre.shape[1], feed, int(s["max_new_tokens"]))
        torch.cuda.synchronize(); t = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
        resv = torch.cuda.max_memory_reserved() / 2**30
        good(f"T={pre.shape[1]:6d} {s['task']:15s} ratio={orig / len(blob):7.1f} time={t:5.1f}s peak_alloc={peak:5.1f}GB "
             f"peak_reserved={resv:5.1f}GB out={tok.decode(out)[:40]!r}")
        if t > 30:   # A6000 timing; RTX 5090 is faster, but keep >=2x margin to the 60 s limit
            fail(f"time {t:.1f}s: less than 2x margin to the 60s limit")
        if peak > MEM_GB - 2.0:   # reserved grows to fill the cap (allocator cache); live allocations are what OOM
            fail(f"peak allocated {peak:.1f}GB: less than 2GB headroom under the {MEM_GB}GB cap")
    except Poison as e:
        fail(str(e))
    except torch.OutOfMemoryError as e:
        fail(f"OOM at T={pre.shape[1]}: {str(e)[:150]}")
    except Exception as e:
        import traceback; traceback.print_exc()
        fail(f"runtime error at T={pre.shape[1]}: {type(e).__name__}: {e}")
    torch.cuda.empty_cache()

print("\nRESULT:", "ALL CHECKS PASSED ✅" if ok else "SOME CHECKS FAILED ❌")
