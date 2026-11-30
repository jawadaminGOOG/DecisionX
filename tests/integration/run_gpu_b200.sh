#!/usr/bin/env bash
# DecisionX v1 Integration Test — NVIDIA B200 (or H100/H200) via OmniJev/Flide.
#
# Runs Gate 1 (same-precision bundled-vs-isolated TVD < 0.02), Gate 2 (calibration),
# and full W1/W2/W3 concurrency ladder sweeps for OneJev1.6-4B and kev-27b.
#
# Usage:
#   OUT_DIR=./results/b200 ./tests/integration/run_gpu_b200.sh
#   TP_CONFIGS="1,2,4" MODELS="OmniJev/OneJev1.6-4B,jaredpalmer/kev-27b" ./tests/integration/run_gpu_b200.sh
set -euo pipefail

OUT_DIR="${OUT_DIR:-./decisionx_results/nvidia_b200}"
ACCELERATOR="${ACCELERATOR:-nvidia-b200}"
PORT="${PORT:-8000}"
MIN_REQUESTS="${MIN_REQUESTS:-32}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-3}"
CORPUS="${CORPUS:-builtin-public-prose}"
CALIBRATION_SUITE="${CALIBRATION_SUITE:-builtin-triage-10}"
S1MB_LIMIT="${S1MB_LIMIT:-100}"
RUN_FP8="${RUN_FP8:-1}"

mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs"

FLIDE_VER="$(python3 -c 'import importlib.metadata as m; print(m.version("flide"))' 2>/dev/null || echo 'unknown')"
echo "DecisionX NVIDIA GPU integration test | accelerator=${ACCELERATOR} flide=${FLIDE_VER}"

wait_health() {
  local port="$1"
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "ERROR: flide server failed to become healthy on port ${port}" >&2
  return 1
}

run_config() {
  local tag="$1"
  local model="$2"
  local tp="$3"
  local precision="$4"
  local extra_args="$5"
  local concs="$6"

  echo "=== [${tag}] model=${model} tp=${tp} precision=${precision} ==="
  flide serve \
    --model "${model}" \
    --name "${model}" \
    --tp "${tp}" \
    --dtype bfloat16 \
    --host 127.0.0.1 \
    --port "${PORT}" \
    ${extra_args} \
    > "${OUT_DIR}/logs/${tag}.log" 2>&1 &
  local spid=$!
  trap 'kill "${spid}" 2>/dev/null || true' RETURN

  if ! wait_health "${PORT}"; then
    tail -n 40 "${OUT_DIR}/logs/${tag}.log" || true
    return 1
  fi

  if [ "${tp}" -eq 1 ]; then
    decisionx verify \
      --base-url "http://127.0.0.1:${PORT}" \
      --adapter systemone \
      --model "${model}" \
      --workloads W1,W2 \
      --bundles-per-workload 8 \
      --stress-bundles 4 \
      --calibration-suite hotchpotch/S1MB-english-v1 \
      --calibration-limit "${S1MB_LIMIT}" \
      --corpus "${CORPUS}" \
      --tokenizer "${model}" \
      --out "${OUT_DIR}/verify_${tag}_s1mb.json"
  fi

  decisionx bench \
    --base-urls "http://127.0.0.1:${PORT}" \
    --adapter systemone \
    --accelerator "${ACCELERATOR}" \
    --physical-chips "${tp}" \
    --topology "single-node-${tp}x" \
    --engine flide \
    --engine-version "${FLIDE_VER}" \
    --model "${model}" \
    --precision "${precision}" \
    --tp "${tp}" \
    --dp 1 \
    --workloads W1,W2,W3 \
    --conc-list "${concs}" \
    --min-requests "${MIN_REQUESTS}" \
    --warmup-requests "${WARMUP_REQUESTS}" \
    --corpus "${CORPUS}" \
    --tokenizer "${model}" \
    --calibration-suite "${CALIBRATION_SUITE}" \
    --out-dir "${OUT_DIR}/${tag}"

  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  trap - RETURN
  sleep 3
}

GPU_COUNT="$(python3 -c 'import torch; print(torch.cuda.device_count())')"
echo "Detected ${GPU_COUNT} GPU(s)"

run_config "onejev4b_bf16_tp1" "OmniJev/OneJev1.6-4B" 1 "bf16" "" "1,2,4,8,16,32"
run_config "kev27b_bf16_tp1" "jaredpalmer/kev-27b" 1 "bf16" "--format drex --format-arg context=32768" "1,2,4,8,16,32"

if [ "${GPU_COUNT}" -ge 2 ]; then
  run_config "kev27b_bf16_tp2" "jaredpalmer/kev-27b" 2 "bf16" "--format drex --format-arg context=32768" "1,2,4,8,16"
fi
if [ "${GPU_COUNT}" -ge 4 ]; then
  run_config "kev27b_bf16_tp4" "jaredpalmer/kev-27b" 4 "bf16" "--format drex --format-arg context=32768" "1,2,4,8"
fi
if [ "${RUN_FP8}" -eq 1 ]; then
  run_config "kev27b_fp8_tp1" "jaredpalmer/kev-27b" 1 "fp8" "--format drex --format-arg context=32768 --quantize fp8" "1,2,4,8,16,32"
fi

echo "Done. Results written to ${OUT_DIR}"
