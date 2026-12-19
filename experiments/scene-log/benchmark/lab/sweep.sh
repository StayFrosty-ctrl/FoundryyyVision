#!/usr/bin/env bash
# All selection is completed without using test results.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=.:${PYTHONPATH:-}
job=$1
rounds=${2:-0,1,2,3}
pids=()
for rank in {0..7};do
 if [[ $job == pairs ]];then
   CUDA_VISIBLE_DEVICES=$rank python -u pair_trials.py "$rank" >"train-$job-$rank.log" 2>&1 &
 else
   CUDA_VISIBLE_DEVICES=$rank python -u experiments.py "$job" "$rank" "$rounds" >"train-$job-$rank.log" 2>&1 &
 fi
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
if [[ $job == pairs ]];then
 CUDA_VISIBLE_DEVICES=3 python -u pair_trials.py test
else
 CUDA_VISIBLE_DEVICES=1 python -u experiments.py "$job" test "$rounds" 8
fi
