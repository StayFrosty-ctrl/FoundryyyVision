#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=2
source ./workers.sh
for name in hmdb ucf; do
 wave 8 "gate-$name" motion_gate.py "$name"
 for i in 0 1;do CUDA_VISIBLE_DEVICES=$i python -u motion_gate.py "$name" "$i" test;done
done
