# usage: bash runs/build_b.sh NAME GPU "EXTRA ENVS"   -> sub38 env + extras on subs/v58, plus a direct check vs sub38
set -uo pipefail
NAME=$1; GPU=$2; X=$3
E="$(cat runs/E_sub38.env) $X"; echo "$E" > runs/E_${NAME}.env
bash runs/build_sub.sh $NAME ${SRC:-subs/v58} $GPU "$E"
export CUDA_VISIBLE_DEVICES=$GPU KVH_QMODE=after PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset KVC_ZCACHE
.venv/bin/python -m kvh.check_identical subs/sub38_cand subs/${NAME}_cand 12 | tee logs/${NAME}_vs38.log
grep -n "^KEEP = \|^QA_STEP = \|^QA_KONLY = \|^NEEDLE_H = \|^RW_LIST_KEEP = " subs/${NAME}_cand/compress.py | cut -c1-80 | tee logs/${NAME}_frozen.log
touch logs/${NAME}_bdone
