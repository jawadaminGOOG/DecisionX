#!/usr/bin/env bash
# DecisionX VRAM/SM-Aware NVIDIA GPU Integration Runner (OmniJev/Flide).
#
# Supports H100 SXM (a3-highgpu), H200, B200, GCE G4 RTX PRO 6000 (g4-standard, auto NCCL_P2P_LEVEL=SYS),
# L4 (g2-standard, TP=4 for 27B), and A100-40GB/80GB (a2-highgpu, auto RUN_FP8=0, TP=2/4 for 27B).
#
# Automatically detects GPU model, VRAM, SM compute capability, and driver version; runs per-config
# Gate 1 + S1MB verification (`--tp/--dp/--precision`) for every `(model, tp, precision)` layout;
# and embeds `--verify-json` across 3-trial closed-loop W1/W2/W3 sweeps.
#
# Usage:
#   OUT_DIR=./results/h100 ./tests/integration/run_gpu.sh
#   ACCELERATOR=nvidia-rtx-pro-6000 OUT_DIR=./results/g4 ./tests/integration/run_gpu.sh
set -euo pipefail

PORT="${PORT:-8000}"
TRIALS="${TRIALS:-3}"
MIN_DURATION_SEC="${MIN_DURATION_SEC:-20}"
MIN_REQUESTS="${MIN_REQUESTS:-24}"
W3_MIN_REQUESTS="${W3_MIN_REQUESTS:-16}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-2}"
CORPUS="${CORPUS:-HuggingFaceFW/fineweb-edu:sample-10BT}"
CORPUS_REVISION="${CORPUS_REVISION:-}"
CALIBRATION_SUITE="${CALIBRATION_SUITE:-hotchpotch/S1MB-english-v1}"
CALIBRATION_REVISION="${CALIBRATION_REVISION:-}"
S1MB_LIMIT="${S1MB_LIMIT:-100}"
WAIT_TIMEOUT_SEC="${WAIT_TIMEOUT_SEC:-600}"

# Auto-detect GPU hardware topology (count, model name, VRAM MiB, SM capability, driver major)
GPU_COUNT="$( (nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true) | wc -l | tr -d ' ')"
if [ -z "${GPU_COUNT}" ] || [ "${GPU_COUNT}" -eq 0 ]; then
  GPU_COUNT="$(python3 -c 'import torch; print(torch.cuda.device_count())')"
fi
GPU_NAME="$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
VRAM_MIB="$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || echo '0')"
if ! [[ "${VRAM_MIB}" =~ ^[0-9]+$ ]]; then
  VRAM_MIB=0
fi
VRAM_GB=$(( (VRAM_MIB + 512) / 1024 ))
DRIVER_MAJOR="$(nvidia-smi -i 0 --query-gpu=driver_version --format=csv,noheader 2>/dev/null | cut -d. -f1 | tr -d '[:space:]' || echo '580')"
if ! [[ "${DRIVER_MAJOR}" =~ ^[0-9]+$ ]]; then
  DRIVER_MAJOR=580
fi
SM_CAP="$(python3 -c 'import torch; maj, min_ = torch.cuda.get_device_capability(0); print(maj * 10 + min_)' 2>/dev/null || echo '90')"
if ! [[ "${SM_CAP}" =~ ^[0-9]+$ ]]; then
  SM_CAP=90
fi

detect_accelerator() {
  if [ -n "${ACCELERATOR:-}" ]; then
    echo "${ACCELERATOR}"
    return
  fi
  case "${GPU_NAME}" in
    *B200*) echo "nvidia-b200" ;;
    *H200*) echo "nvidia-h200" ;;
    *H100*) echo "nvidia-h100" ;;
    *RTX*PRO*6000*|*6000*Blackwell*) echo "nvidia-rtx-pro-6000" ;;
    *L40S*) echo "nvidia-l40s" ;;
    *L4*) echo "nvidia-l4" ;;
    *A100*)
      if [ "${VRAM_GB}" -le 45 ]; then
        echo "nvidia-a100-40gb"
      else
        echo "nvidia-a100-80gb"
      fi
      ;;
    *) echo "nvidia-gpu" ;;
  esac
}

ACCELERATOR="$(detect_accelerator)"
OUT_DIR="${OUT_DIR:-./decisionx_results/${ACCELERATOR}}"
mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs"

FLIDE_VER="$(python3 -c 'import importlib.metadata as m; print(m.version("flide"))' 2>/dev/null || echo '0.2.3')"

# Disable FP8 on SM80 (A100 lacks native FP8 tensor cores); default BF16 certified track everywhere
if [ "${SM_CAP}" -lt 89 ] || [ "${ACCELERATOR}" = "nvidia-a100-40gb" ] || [ "${ACCELERATOR}" = "nvidia-a100-80gb" ]; then
  RUN_FP8=0
else
  RUN_FP8="${RUN_FP8:-0}"
fi

# GCE G4 (RTX PRO 6000, PCIe Gen5 without NVLink) requires NCCL_P2P_LEVEL=SYS for multi-GPU all-reduce
AUTO_NCCL_P2P_LEVEL=""
if [ "${ACCELERATOR}" = "nvidia-rtx-pro-6000" ] || [ "${SM_CAP}" -eq 120 ]; then
  AUTO_NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
fi

echo "DecisionX GPU Runner | accel=${ACCELERATOR} (${GPU_NAME}, ${VRAM_GB}GB, SM${SM_CAP}, driver=${DRIVER_MAJOR})"
echo "  gpus=${GPU_COUNT} flide=${FLIDE_VER} run_fp8=${RUN_FP8} nccl_p2p=${AUTO_NCCL_P2P_LEVEL:-default}"

ACTIVE_SPID=""
cleanup_server() {
  if [ -n "${ACTIVE_SPID}" ]; then
    kill "${ACTIVE_SPID}" 2>/dev/null || true
    wait "${ACTIVE_SPID}" 2>/dev/null || true
    ACTIVE_SPID=""
  fi
}
trap cleanup_server INT TERM EXIT

wait_health() {
  local port="$1"
  local spid="$2"
  local logf="$3"
  local max_iters=$(( WAIT_TIMEOUT_SEC / 2 ))
  for (( iter=1; iter<=max_iters; iter++ )); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2)" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "${spid}" 2>/dev/null; then
      echo "ERROR: flide exited before port ${port} became healthy" >&2
      tail -n 60 "${logf}" >&2 || true
      return 1
    fi
    sleep 2
  done
  echo "ERROR: flide server failed to become healthy on port ${port} within ${WAIT_TIMEOUT_SEC}s" >&2
  tail -n 60 "${logf}" >&2 || true
  return 1
}

resolve_checkpoint_sha() {
  local model_id="$1"
  python3 -c "
from huggingface_hub import HfApi
try:
    print(HfApi().model_info('${model_id}').sha or '')
except Exception:
    print('')
" 2>/dev/null || true
}

run_gpu_config() {
  local tag="$1"
  local model="$2"
  local tp="$3"
  local precision="$4"
  local extra_args="$5"
  local concs="$6"
  local w3_concs="$7"

  if [ "${tp}" -gt "${GPU_COUNT}" ]; then
    echo "SKIP [${tag}]: requires TP=${tp}, host has ${GPU_COUNT} GPU(s)"
    return 0
  fi

  echo "=== [${tag}] accel=${ACCELERATOR} model=${model} tp=${tp} precision=${precision} ==="
  local ckpt_sha
  ckpt_sha="$(resolve_checkpoint_sha "${model}")"
  local logf="${OUT_DIR}/logs/${tag}.log"
  local verify_json="${OUT_DIR}/verify_${tag}.json"

  (
    if [ "${tp}" -gt 1 ] && [ -n "${AUTO_NCCL_P2P_LEVEL}" ]; then
      export NCCL_P2P_LEVEL="${AUTO_NCCL_P2P_LEVEL}"
    fi
    exec flide serve \
      --model "${model}" \
      --name "${model}" \
      --tp "${tp}" \
      --dtype bfloat16 \
      --host 127.0.0.1 \
      --port "${PORT}" \
      ${extra_args}
  ) > "${logf}" 2>&1 &
  ACTIVE_SPID=$!

  if ! wait_health "${PORT}" "${ACTIVE_SPID}" "${logf}"; then
    cleanup_server
    return 1
  fi

  local rev_args=()
  [ -n "${CORPUS_REVISION}" ] && rev_args+=(--corpus-revision "${CORPUS_REVISION}")
  [ -n "${CALIBRATION_REVISION}" ] && rev_args+=(--calibration-revision "${CALIBRATION_REVISION}")

  decisionx verify \
    --base-url "http://127.0.0.1:${PORT}" \
    "${rev_args[@]}" \
    --adapter systemone \
    --model "${model}" \
    --precision "${precision}" \
    --tp "${tp}" \
    --dp 1 \
    --workloads W1,W2,W3 \
    --bundles-per-workload 4 \
    --stress-bundles 2 \
    --calibration-suite "${CALIBRATION_SUITE}" \
    --calibration-limit "${S1MB_LIMIT}" \
    --corpus "${CORPUS}" \
    --tokenizer "${model}" \
    --out "${verify_json}"

  local common_bench_args=(
    --base-urls "http://127.0.0.1:${PORT}"
    --adapter systemone
    --accelerator "${ACCELERATOR}"
    --physical-chips "${tp}"
    --topology "single-node-${tp}x"
    --engine flide
    --engine-version "${FLIDE_VER}"
    --model "${model}"
    --precision "${precision}"
    --tp "${tp}"
    --dp 1
    --min-duration-sec "${MIN_DURATION_SEC}"
    --warmup-requests "${WARMUP_REQUESTS}"
    --trials "${TRIALS}"
    --corpus "${CORPUS}"
    --tokenizer "${model}"
    --verify-json "${verify_json}"
    --out-dir "${OUT_DIR}/${tag}"
  )
  [ "${precision}" = "bf16" ] && common_bench_args+=(--require-certified)
  [ -n "${ckpt_sha}" ] && common_bench_args+=(--checkpoint-sha "${ckpt_sha}")
  [ -n "${CORPUS_REVISION}" ] && common_bench_args+=(--corpus-revision "${CORPUS_REVISION}")

  decisionx bench \
    "${common_bench_args[@]}" \
    --workloads W1,W2 \
    --conc-list "${concs}" \
    --min-requests "${MIN_REQUESTS}"

  decisionx bench \
    "${common_bench_args[@]}" \
    --workloads W3 \
    --conc-list "${w3_concs}" \
    --min-requests "${W3_MIN_REQUESTS}"

  cleanup_server
  sleep 3
}

# 1. OmniJev/OneJev1.6-4B (fits TP=1 on all >= 16 GB GPUs)
run_gpu_config "onejev4b_bf16_tp1" "OmniJev/OneJev1.6-4B" 1 "bf16" "" "1,2,4,8" "1,2,4,8"

# 2. jaredpalmer/kev-27b (VRAM-aware minimum valid TP selection; every TP verified independently)
KEV_FMT="--format drex --format-arg context=32768"
if [ "${ACCELERATOR}" = "nvidia-l4" ] || [ "${VRAM_GB}" -lt 30 ]; then
  # L4 24 GB requires TP=4 and tighter context/concurrency cap
  KEV_FMT="--format drex --format-arg context=20480"
  if [ "${GPU_COUNT}" -ge 4 ]; then
    run_gpu_config "kev27b_bf16_tp4" "jaredpalmer/kev-27b" 4 "bf16" "${KEV_FMT}" "1,2,4,8" "1,2,4,8"
  else
    echo "SKIP kev-27b on ${ACCELERATOR} (${VRAM_GB}GB): requires >= 4 GPUs (found ${GPU_COUNT})"
  fi
elif [ "${VRAM_GB}" -lt 70 ]; then
  # A100-40GB / 48 GB class: minimum valid TP=2, plus TP=4
  KEV_FMT="--format drex --format-arg context=20480"
  if [ "${GPU_COUNT}" -ge 2 ]; then
    run_gpu_config "kev27b_bf16_tp2" "jaredpalmer/kev-27b" 2 "bf16" "${KEV_FMT}" "1,2,4,8" "1,2,4,8"
  fi
  if [ "${GPU_COUNT}" -ge 4 ]; then
    run_gpu_config "kev27b_bf16_tp4" "jaredpalmer/kev-27b" 4 "bf16" "${KEV_FMT}" "1,2,4,8" "1,2,4,8"
  fi
else
  # H100 (80GB), G4 RTX PRO 6000 (96GB), A100-80GB, H200, B200: TP=1, TP=2, TP=4
  run_gpu_config "kev27b_bf16_tp1" "jaredpalmer/kev-27b" 1 "bf16" "${KEV_FMT}" "1,2,4,8" "1,2,4,8"
  if [ "${GPU_COUNT}" -ge 2 ]; then
    run_gpu_config "kev27b_bf16_tp2" "jaredpalmer/kev-27b" 2 "bf16" "${KEV_FMT}" "1,2,4,8" "1,2,4,8"
  fi
  if [ "${GPU_COUNT}" -ge 4 ]; then
    run_gpu_config "kev27b_bf16_tp4" "jaredpalmer/kev-27b" 4 "bf16" "${KEV_FMT}" "1,2,4,8" "1,2,4,8"
  fi
fi

if [ "${RUN_FP8}" -eq 1 ]; then
  run_gpu_config "kev27b_fp8_tp1" "jaredpalmer/kev-27b" 1 "fp8" "${KEV_FMT} --quantize fp8" "1,2,4,8" "1,2,4,8"
fi

echo "Done. Results written to ${OUT_DIR}"
