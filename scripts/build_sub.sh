# usage: bash runs/build_sub.sh NAME SRC_SUB GPU "KVC_A=1 KVC_B=2 ..."   (waits for the GPU queue named in WAIT_FOR)
set -uo pipefail
NAME=$1; SRC=$2; GPU=$3; ENVS=$4
for w in ${WAIT_FOR:-}; do while tmux has-session -t =$w 2>/dev/null; do sleep 10; done; done
export CUDA_VISIBLE_DEVICES=$GPU KVH_QMODE=after PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset KVC_ZCACHE
rm -rf subs/${NAME}_cand
.venv/bin/python -m kvh.make_sub $SRC subs/${NAME}_cand $ENVS
.venv/bin/python -m kvh.check_identical subs/sub25_cand subs/${NAME}_cand 12 | tee logs/${NAME}_vs25.log
.venv/bin/python -m kvh.precheck subs/${NAME}_cand 29 | tee logs/${NAME}_precheck.log || true
.venv/bin/python -m kvh.check_identical subs/${NAME}_cand $SRC 3 $ENVS | tee logs/${NAME}_devmatch.log
md5sum subs/${NAME}_cand/compress.py subs/${NAME}_cand/assets.pt | tee logs/${NAME}_md5.log
touch logs/${NAME}_done
