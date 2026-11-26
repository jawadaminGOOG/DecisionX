#!/usr/bin/env bash
# DecisionX v1 Integration Test — Cloud TPU v7x (Ironwood) via TorchTPU.
#
# Runs Gate 1 (same-precision bundled-vs-isolated TVD < 0.01), Gate 2 (calibration),
# and W1/W2/W3 concurrency ladder sweeps for jaredpalmer/kev-27b across TP=1 (DP=8),
# TP=2 (1 chip / 2 TensorCores), and TP=4 (2 chips / 4 TensorCores).
#
# Prerequisites:
#   - TorchTPU environment with `kev27b_tpu_server.py` (or set SERVER_SCRIPT)
#   - `pip install decisionx` and `jaredpalmer/kev` on PYTHONPATH
#
# Usage:
#   SERVER_SCRIPT=/path/to/kev27b_tpu_server.py OUT_DIR=./results/tpu_v7x ./tests/integration/run_tpu_v7x.sh
set -euo pipefail

OUT_DIR="${OUT_DIR:-./decisionx_results/tpu_v7x}"
MODEL_PATH="${MODEL_PATH:-jaredpalmer/kev-27b}"
MODEL_ID="${MODEL_ID:-jaredpalmer/kev-27b}"
SERVER_SCRIPT="${SERVER_SCRIPT:-./kev27b_tpu_server.py}"
ENGINE_VERSION="${ENGINE_VERSION:-nightly-20261124}"
BASE_PORT="${BASE_PORT:-8008}"
MIN_REQUESTS="${MIN_REQUESTS:-32}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-2}"
CORPUS="${CORPUS:-builtin-public-prose}"
CALIBRATION_SUITE="${CALIBRATION_SUITE:-builtin-triage-10}"
S1MB_LIMIT="${S1MB_LIMIT:-100}"

mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs"

if [ ! -f "${SERVER_SCRIPT}" ]; then
  echo "ERROR: SERVER_SCRIPT not found at ${SERVER_SCRIPT}" >&2
  exit 1
fi

wait_ports() {
  local base_port="$1"
  local count="$2"
  for (( i=0; i<count; i++ )); do
    local p=$(( base_port + i ))
    local ok=0
    for _ in $(seq 1 240); do
      if curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1; then
        ok=1
        break
      fi
      sleep 2
    done
    if [ "${ok}" -ne 1 ]; then
      echo "ERROR: TorchTPU server failed to become healthy on port ${p}" >&2
      return 1
    fi
  done
}

run_tpu_config() {
  local tag="$1"
  local tp="$2"
  local dp="$3"
  local nproc="$4"
  local topo="$5"
  local chips="$6"
  local concs="$7"

  echo "=== [${tag}] TP=${tp} DP=${dp} NPROC=${nproc} TOPO=${topo} chips=${chips} ==="
  local sb=""
  for (( i=0; i<nproc; i++ )); do
    [ -n "${sb}" ] && sb="${sb},"
    sb="${sb}localhost:$(( 8070 + i ))"
  done

  unset JOB_COMPLETION_INDEX TPU_WORKER_HOSTNAMES || true
  export TORCH_TPU_TOPOLOGY="${topo}"
  export TORCH_TPU_SLICEBUILDER_ADDRESSES="${sb}"
  export ALLOW_MULTIPLE_LIBTPU_LOAD=1

  python3 -m torch.distributed.run \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29500 \
    --nproc_per_node="${nproc}" \
    "${SERVER_SCRIPT}" \
    --model "${MODEL_PATH}" --device tpu --host 127.0.0.1 \
    --base-port "${BASE_PORT}" --tp-size "${tp}" \
    > "${OUT_DIR}/logs/${tag}.log" 2>&1 &
  local spid=$!
  trap 'kill "${spid}" 2>/dev/null || true' RETURN

  if ! wait_ports "${BASE_PORT}" "${dp}"; then
    tail -n 40 "${OUT_DIR}/logs/${tag}.log" || true
    return 1
  fi

  local urls=""
  for (( i=0; i<dp; i++ )); do
    [ -n "${urls}" ] && urls="${urls},"
    urls="${urls}http://127.0.0.1:$(( BASE_PORT + i ))"
  done

  if [ "${tp}" -eq 1 ]; then
    decisionx verify \
      --base-url "http://127.0.0.1:${BASE_PORT}" \
      --adapter systemone \
      --model "${MODEL_ID}" \
      --workloads W1,W2 \
      --bundles-per-workload 8 \
      --stress-bundles 4 \
      --calibration-suite hotchpotch/S1MB-english-v1 \
      --calibration-limit "${S1MB_LIMIT}" \
      --corpus "${CORPUS}" \
      --tokenizer "${MODEL_PATH}" \
      --out "${OUT_DIR}/verify_${tag}_s1mb.json"
  fi

  decisionx bench \
    --base-urls "${urls}" \
    --adapter systemone \
    --accelerator tpu-v7x \
    --physical-chips "${chips}" \
    --topology "2x2x1-tp${tp}-dp${dp}" \
    --engine torchtpu-systemone \
    --engine-version "${ENGINE_VERSION}" \
    --model "${MODEL_ID}" \
    --precision bf16 \
    --tp "${tp}" \
    --dp "${dp}" \
    --workloads W1,W2 \
    --conc-list "${concs}" \
    --min-requests "${MIN_REQUESTS}" \
    --warmup-requests "${WARMUP_REQUESTS}" \
    --corpus "${CORPUS}" \
    --tokenizer "${MODEL_PATH}" \
    --calibration-suite "${CALIBRATION_SUITE}" \
    --out-dir "${OUT_DIR}/${tag}"

  decisionx bench \
    --base-urls "${urls}" \
    --adapter systemone \
    --accelerator tpu-v7x \
    --physical-chips "${chips}" \
    --topology "2x2x1-tp${tp}-dp${dp}" \
    --engine torchtpu-systemone \
    --engine-version "${ENGINE_VERSION}" \
    --model "${MODEL_ID}" \
    --precision bf16 \
    --tp "${tp}" \
    --dp "${dp}" \
    --workloads W3 \
    --conc-list "${concs}" \
    --min-requests 16 \
    --warmup-requests 1 \
    --corpus "${CORPUS}" \
    --tokenizer "${MODEL_PATH}" \
    --calibration-suite "${CALIBRATION_SUITE}" \
    --out-dir "${OUT_DIR}/${tag}_w3" || true

  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  trap - RETURN
  sleep 5
}

run_tpu_config "v7x_kev27b_bf16_tp1_dp8" 1 8 8 "2,2,1,2" "4.0" "1,2,4,8,16,32"
run_tpu_config "v7x_kev27b_bf16_tp2" 2 1 2 "1,1,1,2" "1.0" "1,2,4"
run_tpu_config "v7x_kev27b_bf16_tp4" 4 1 4 "1,2,1,2" "2.0" "1,2,4"

echo "Done. Results written to ${OUT_DIR}"
