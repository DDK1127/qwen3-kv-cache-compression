"""Incremental evaluation of reviewed branches against the frozen #963 holdout.

python -m kvh.reuse_sweep --candidate 20 --replay
python -m kvh.reuse_sweep --candidate 21 --noise --replay
python -m kvh.reuse_sweep --candidate 35 --plan
Run from ~/kv-hackathon with the same model and GPU environment as kvh.sweep.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from kvh.qa_cluster import parse_documents

ROOT = Path("runs/sweeps")
BASELINE = {
    "subs/sub16_cand/compress.py": "2e999174bafacd4f2ef7f998c78f354f",
    "subs/sub16_cand/assets.pt": "1c6fc37251805bd18de0076da50cb569",
    "kvh/core.py": "439c1cbbac651fd06856920a8297ac76",
    "kvh/sweep.py": "f894ba4294557a5bade18bd3a3ff0fdd",
    "data/holdout.jsonl": "06f8dfa112c3913967db7fdd20c3165b",
    "runs/refA_holdout/preds.jsonl": "8118337c4e833c514b10f9789759187c",
}
# Only these frozen code paths have been audited for reuse. Each tuple contains
# source, original plain sweep and original perturbed subset fingerprints.
APPROVED = {
    20: ("77d9204c6faef8a8740aac8a7487e851", "dc921da2eca6336a8cba6d0bd218f9be",
         "7244cdf4ecb72f5f37cfc43908d38fcb"),
    21: ("bfe6c691c70443d868334325a2c9da18", "023a180e2747dfb7cb1f51c80337560d",
         "06cb8af489b6c78b3fadaf0b72bcb6f4"),
    35: ("1d46765de924a25e5db3b05602bb8bf1", None, None),
}


def check(path, expected):
    if hashlib.md5(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Fingerprint mismatch for {path}. Run a fresh full sweep.")


def rows(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row["i"] in result:
            raise ValueError(f"Repeated sample in {path}")
        result[row["i"]] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=int, choices=APPROVED, required=True)
    parser.add_argument("--noise", action="store_true", help="0.0039, seed 1")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--replay", action="store_true", help="use an audited completed sweep")
    mode.add_argument("--run", action="store_true", help="run affected tasks on GPU")
    args = parser.parse_args()
    n = args.candidate
    if os.getenv("KVH_QMODE", "after") != "after" or os.getenv("KVH_MODEL", "Qwen/Qwen3-8B") != "Qwen/Qwen3-8B":
        raise ValueError("This baseline requires Qwen/Qwen3-8B and question-after mode.")
    for path, digest in BASELINE.items():
        check(path, digest)
    folder = "subs/v35" if n == 35 else f"subs/sub{n}_cand"
    check(f"{folder}/compress.py", APPROVED[n][0])
    if n == 35:
        check("kvh/qa_cluster.py", "fd3fd1aa5675c22a5ea3861222dee406")
    else:
        check(f"{folder}/assets.pt", BASELINE["subs/sub16_cand/assets.pt"])
    prefix = "P1" if args.noise else "H"
    base_path = ROOT / f"{prefix}_sub16_frozen_preds.jsonl"
    check(base_path, "8d9bc7d0100afed32b79a45f44969522" if args.noise else "0b11f620a922dbbc19769730ef7f780d")
    base = rows(base_path)
    data = list(map(json.loads, Path("data/holdout.jsonl").read_text().splitlines()))
    expected = {i for i,s in enumerate(data) if s["task"] not in {"niah_single_1","vt"}}
    if base.keys() != expected or len(expected) != 70:
        raise ValueError("Base coverage mismatch")
    tasks = {"qa_2"} if n == 35 else {"qa_1", "qa_2", "fwe"}
    active = {i for i in base if data[i]["task"] in tasks}
    reuse = expected - active
    if n == 35 and any(len(parse_documents(data[i]["context"].rstrip())) >= 30 for i in reuse):
        raise ValueError("A titled context would be skipped. Expand the evaluation set.")
    name = f"{prefix}_delta{n}"
    env = "KVC_CLUSTER_BOOST=1.5" if n == 35 else ""
    cmd = [sys.executable, "-m", "kvh.sweep", "--sub", folder, "--data", "data/holdout.jsonl",
           "--ref", "runs/refA_holdout", "--tasks", ",".join(sorted(tasks)), "--name", name,
           "--cfg", "delta:" + env]
    if args.noise:
        cmd += ["--perturb", "0.0039", "--pseed", "1"]
    print(f"{len(active)} affected, {len(reuse)} reused, {sum(base[i]['t'] for i in reuse):.0f} baseline seconds skipped")
    if args.plan:
        print(cmd)
        return
    if args.replay:
        if n == 35:
            parser.error("v35 needs --run")
        source = ROOT / (f"P1_sub{n}_focus_preds.jsonl" if args.noise else f"H_sub{n}_frozen_preds.jsonl")
        check(source, APPROVED[n][2 if args.noise else 1])
        fresh = rows(source)
        if not args.noise:
            for i in reuse:
                if any(fresh[i][k] != base[i][k] for k in ("pred","score","orig","comp","ref_score","task")):
                    raise ValueError(f"Changed output outside selected branch at {i}")
            fresh = {i:fresh[i] for i in active}
    else:
        source = ROOT / f"{name}_preds.jsonl"
        if source.exists():
            raise FileExistsError(source)
        subprocess.run(cmd, check=True, env={k:v for k,v in os.environ.items() if not k.startswith("KVC_")})
        fresh = rows(source)
    if fresh.keys() != active:
        raise ValueError("Incomplete or unexpected rerun")
    for i,r in fresh.items():
        if any(r[k] != base[i][k] for k in ("task","orig","ref_score")):
            raise ValueError(f"Reference mismatch at {i}")
    merged = {**base, **fresh}
    total = lambda k: sum(r[k] for r in merged.values())
    report = {"candidate":n, "source":str(source), "baseline":str(base_path),
              "replayed":args.replay, "command":cmd, "affected":sorted(active), "reused":sorted(reuse),
              "performance":100*total("score")/total("ref_score"), "ratio":total("orig")/total("comp"),
              "lost_vs_baseline":[i for i in sorted(active) if merged[i]["score"] < base[i]["score"]]}
    dest = ROOT / f"{name}_merged.json"
    with tempfile.NamedTemporaryFile("w",dir=ROOT,delete=False) as tmp:
        json.dump(report,tmp,indent=2)
    os.replace(tmp.name,dest)
    print(dest, report["ratio"], report["performance"], report["lost_vs_baseline"])


if __name__ == "__main__":
    main()
