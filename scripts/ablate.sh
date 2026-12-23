#!/bin/bash
# usage: ablate.sh NAME "ENV=.. ENV=.." [data]
cd ~/kv-hackathon
NAME=$1; ENVS=$2; DATA=${3:-data/quick.jsonl}
rm -rf runs/$NAME
env $ENVS CUDA_VISIBLE_DEVICES=${GPU:-0} .venv/bin/python -m kvh.run_eval --sub ${SUB:-subs/v1} --data $DATA --out runs/$NAME --ref runs/ref_quick > logs/$NAME.log 2>&1
rm -rf runs/$NAME/blobs
python3 -c "import json;d=json.load(open('runs/$NAME/summary.json'));print('$NAME', '$ENVS', 'ratio=%.1f perf=%.1f same=%d'%(d['ratio'],d['performance'],d['same_text']))" 2>/dev/null || echo "$NAME FAILED"
