# usage: bash runs/validate_sub.sh NAME SRC_SUB GPU ENVFILE  -> full hit + list validation of the exact config vs sub25
set -uo pipefail
NAME=$1; SRC=$2; GPU=$3; E="$(cat $4)"
for w in ${WAIT_FOR:-}; do while tmux has-session -t =$w 2>/dev/null; do sleep 10; done; done
export CUDA_VISIBLE_DEVICES=$GPU KVH_QMODE=after PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KVC_ZCACHE=runs/zcache
H=niah_single_2,niah_single_3,niah_multikey_1,niah_multiquery,niah_multivalue
for D in holdout dev final; do
  .venv/bin/python -m kvh.sweep --sub $SRC --data data/$D.jsonl --ref runs/refA_$D --tasks $H --name VAL_${NAME}_$D --cfg "x:$E"
done
.venv/bin/python -m kvh.sweep --sub $SRC --data data/holdout.jsonl --ref runs/refA_holdout --tasks $H --name VAL_${NAME}_holdoutp --perturb 0.0039 --pseed 1 --cfg "x:$E"
.venv/bin/python -m kvh.sweep --sub $SRC --data data/mk2fmt_orig.jsonl --ref runs/ref_mk2fmt_orig --name VAL_${NAME}_mk2a --cfg "x:$E"
.venv/bin/python -m kvh.sweep --sub $SRC --data data/mk2b_orig.jsonl --ref runs/ref_mk2b_orig --name VAL_${NAME}_mk2b --cfg "x:$E"
.venv/bin/python -m kvh.sweep --sub $SRC --data data/mk2fmt_orig.jsonl --ref runs/ref_mk2fmt_orig --name VAL_${NAME}_mk2p --perturb 0.0039 --pseed 1 --cfg "x:$E"
touch logs/val_${NAME}_done
