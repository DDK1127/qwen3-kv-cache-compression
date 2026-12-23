"""Convert the teammate's LongBench-E verification subset (30 real-text QA items, data/verify-longbench-e-30.json on the
neko branch) into our jsonl format: context = user content before the final question block, question = that block
(fed after decompress, like the official grader). OOD check for the hidden test set (not RULER-like).
  python -m kvh.make_lb30 SRC.json data/lb30.jsonl"""
import json
import sys


def main(src, dst):
    d = json.load(open(src))
    out, diff = [], []
    for e in d["examples"]:
        p = e["prompt"]
        head = "<|im_start|>user\n"
        assert p.startswith(head), p[:40]
        content = p[len(head):p.index("<|im_end|>\n<|im_start|>assistant")]
        q = content.rindex("\n\nQuestion: ")
        k = content.rindex("\n\n", 0, q)          # start of the instruction line that introduces the question
        ctx, ques = content[:k], content[k + 2:]
        if ctx.rstrip() + "\n\n" + ques.strip() != content.rstrip():   # whitespace-only difference at the seam
            diff.append(e["id"][:8])
        task = "qa_lb_" + e["source_config"][:-2]
        ans = [a.strip().rstrip("。.").strip() or a for a in e["reference_answers"]]
        out.append({"context": ctx, "question": ques, "answer": ans, "task": task,
                    "max_new_tokens": 64 if "multifield" in task else 32, "n_tokens": e["input_tokens"], "src": e["id"]})
    with open(dst, "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"whitespace-only seam differences: {diff}")
    print(f"{len(out)} items -> {dst}", {t: sum(o['task'] == t for o in out) for t in {o['task'] for o in out}})


if __name__ == "__main__":
    main(*sys.argv[1:])
