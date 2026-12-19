#!/usr/bin/env bash
# Sequential reproduction of the overlapping experiments in a fresh private directory.
set -euo pipefail
source ./workers.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
bash launch.sh
for engine in kin jepa;do
  wave 8 "encode-$engine" encode.py "$engine" once
  wave 8 "stress-$engine" encode.py "$engine" once stress
  pids=()
  for i in {0..7};do
    CUDA_VISIBLE_DEVICES=$i python -u dense.py "$i" "$engine" >"dense-$engine-$i.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}";do wait "$pid";done
done
for mode in alt joint; do
  mkdir "$mode"
  (cd "$mode"; ln -s ../{features,jfeatures,hmdb,ucf,pairs,hmdb.json,ucf.json,pairs.json,ut.xls,tv-order.json,contact-windows.json,*.py,*.sh} .)
done
for job in hmdb ucf pairs; do
  bash sweep.sh "$job"
  (cd alt; FEATURES=jfeatures bash sweep.sh "$job")
done
(cd joint; JOINT=1 bash sweep.sh pairs)
wave 8 adapt adapt.py
python adapt.py test
bash timeline.sh
bash blend.sh
bash gate.sh
wave 8 repeat repeat.py
wave 8 few few.py
python download.py
for task in witness close angles zero;do wave 8 "$task" "$task.py";done
python collect.py
