#!/usr/bin/env bash
# Thin wrapper invoking the standalone `decisionx` CLI and plotting precision-separated Pareto charts.
set -euo pipefail

OUT_DIR="./results"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--out-dir" ]] && (( i + 1 < ${#ARGS[@]} )); then
    OUT_DIR="${ARGS[$((i+1))]}"
  fi
done

decisionx bench "$@"
decisionx plot --input-dir "${OUT_DIR}" --out-dir "${OUT_DIR}/report"
