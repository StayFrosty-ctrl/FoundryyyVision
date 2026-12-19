#!/usr/bin/env bash
# Run a wave to completion. Surface worker failures before launching dependent stages.
wave() {
  local count=$1 log=$2 script=$3 rank pid status=0
  shift 3
  local -a pids=()
  for ((rank=0;rank<count;rank++));do
    CUDA_VISIBLE_DEVICES=$rank python -u "$script" "$@" "$rank" >"$log-$rank.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}";do
    wait "$pid" || status=1
  done
  return "$status"
}
