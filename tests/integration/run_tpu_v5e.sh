#!/usr/bin/env bash
# DecisionX Integration Test — Cloud TPU v5e (v5litepod) via Flide + flide-torchtpu v0.3.0+.
#
# Runs Gate 1 (same-precision bundled-vs-isolated TVD < 0.02 + APC-busted cold state-forking),
# Gate 2 (S1MB n=100 calibration), and 3-trial closed-loop W1/W2/W3 sweeps across:
#   - OmniJev/OneJev1.6-4B (TP=1 DP=4/8 with FLIDE_TPU_P_MAX=32 B_MAX=128, TP=4)
#   - jaredpalmer/kev-27b  (TP=8 with KV-head replication + headless vocab-parallel embedding)
#
# Prerequisites:
#   - TorchTPU environment with `flide==0.2.3`, `flide-torchtpu>=0.3.0`, and `decisionx>=0.2.0`.
#
# Usage:
#   OUT_DIR=./results/tpu_v5e ./tests/integration/run_tpu_v5e.sh
set -euo pipefail

OUT_DIR="${OUT_DIR:-./decisionx_results/tpu_v5e}"
ENGINE_VERSION="${ENGINE_VERSION:-$(python3 -c 'import importlib.metadata as m; print(m.version("flide-torchtpu"))' 2>/dev/null || echo '0.3.0')}"
FLIDE_VER="${FLIDE_VER:-$(python3 -c 'import importlib.metadata as m; print(m.version("flide"))' 2>/dev/null || echo '0.2.3')}"
BASE_PORT="${BASE_PORT:-8008}"
MASTER_PORT="${MASTER_PORT:-29500}"
SLICEBUILDER_BASE_PORT="${SLICEBUILDER_BASE_PORT:-8070}"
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
WAIT_TIMEOUT_SEC="${WAIT_TIMEOUT_SEC:-1800}"
FLIDE_TPU_FLAT_LADDER="${FLIDE_TPU_FLAT_LADDER:-1024,2048,4096,8192,20480}"
FLIDE_TPU_ATTN_BQ="${FLIDE_TPU_ATTN_BQ:-256}"
FLIDE_TPU_ATTN_BK="${FLIDE_TPU_ATTN_BK:-512}"
FLIDE_TPU_GDN_IMPL="${FLIDE_TPU_GDN_IMPL:-}"

detect_chip_count() {
  if [ -n "${CHIP_COUNT:-}" ]; then
    echo "${CHIP_COUNT}"
    return
  fi
  python3 -c '
import os
try:
    import torch, torch_tpu
    print(torch.accelerator.device_count())
except Exception:
    chips = [d for d in os.listdir("/dev") if d.startswith("vfio") or d.startswith("accel")]
    print(max(len(chips), 4))
' 2>/dev/null || echo 4
}

CHIP_COUNT="$(detect_chip_count)"
mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs"
echo "DecisionX Cloud TPU v5e integration | chips=${CHIP_COUNT} flide-torchtpu=${ENGINE_VERSION} flide=${FLIDE_VER} tiles=${FLIDE_TPU_ATTN_BQ}x${FLIDE_TPU_ATTN_BK}"

ACTIVE_SPID=""
cleanup_server() {
  if [ -n "${ACTIVE_SPID}" ]; then
    kill "${ACTIVE_SPID}" 2>/dev/null || true
    wait "${ACTIVE_SPID}" 2>/dev/null || true
    ACTIVE_SPID=""
  fi
}
trap cleanup_server INT TERM EXIT

wait_ports() {
  local base_port="$1"
  local count="$2"
  local logf="$3"
  local spid="$4"
  local max_iters=$(( WAIT_TIMEOUT_SEC / 2 ))
  for (( i=0; i<count; i++ )); do
    local p=$(( base_port + i ))
    local ok=0
    for (( iter=1; iter<=max_iters; iter++ )); do
      if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${p}/health', timeout=2)" >/dev/null 2>&1; then
        ok=1
        break
      fi
      if ! kill -0 "${spid}" 2>/dev/null; then
        echo "ERROR: flide-tpu exited before port ${p} became healthy" >&2
        tail -n 60 "${logf}" >&2 || true
        return 1
      fi
      sleep 2
    done
    if [ "${ok}" -ne 1 ]; then
      echo "ERROR: flide-tpu timed out after ${WAIT_TIMEOUT_SEC}s waiting for port ${p}" >&2
      tail -n 60 "${logf}" >&2 || true
      return 1
    fi
  done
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

run_v5e_config() {
  local tag="$1"
  local model_id="$2"
  local fmt_args="$3"
  local tp="$4"
  local dp="$5"
  local topo="$6"
  local concs="$7"
  local w3_concs="$8"
  local p_max="$9"
  local b_max="${10}"

  local nproc=$(( tp * dp ))
  # TPU v5e is single-core-per-chip: physical_chips MUST equal TP * DP
  local physical_chips=$(( tp * dp ))
  if [ "${physical_chips}" -gt "${CHIP_COUNT}" ]; then
    echo "SKIP [${tag}]: requires ${physical_chips} v5e chips, host has ${CHIP_COUNT}"
    return 0
  fi

  echo "=== [${tag}] model=${model_id} bf16 TP=${tp} DP=${dp} physical_chips=${physical_chips} P_MAX=${p_max} B_MAX=${b_max} ==="
  local mdir
  mdir="$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('${model_id}'))")"
  local ckpt_sha
  ckpt_sha="$(resolve_checkpoint_sha "${model_id}")"

  local sb=""
  for (( i=0; i<nproc; i++ )); do
    [ -n "${sb}" ] && sb="${sb},"
    sb="${sb}localhost:$(( SLICEBUILDER_BASE_PORT + i ))"
  done

  local logf="${OUT_DIR}/logs/${tag}.log"
  (
    unset JOB_COMPLETION_INDEX TPU_WORKER_HOSTNAMES || true
    export TORCH_TPU_TOPOLOGY="${topo}"
    export TORCH_TPU_SLICEBUILDER_ADDRESSES="${sb}"
    export ALLOW_MULTIPLE_LIBTPU_LOAD=1
    export FLIDE_BACKEND="tpu"
    export FLIDE_TPU_FLAT_LADDER="${FLIDE_TPU_FLAT_LADDER}"
    export FLIDE_TPU_P_MAX="${p_max}"
    export FLIDE_TPU_B_MAX="${b_max}"
    export FLIDE_TPU_ATTN_BQ="${FLIDE_TPU_ATTN_BQ}"
    export FLIDE_TPU_ATTN_BK="${FLIDE_TPU_ATTN_BK}"
    [ -n "${FLIDE_TPU_GDN_IMPL}" ] && export FLIDE_TPU_GDN_IMPL="${FLIDE_TPU_GDN_IMPL}"
    exec python3 -m torch.distributed.run \
      --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port="${MASTER_PORT}" \
      --nproc_per_node="${nproc}" \
      -m flide_torchtpu.cli serve-dist \
      --model "${mdir}" --name "${model_id}" ${fmt_args} \
      --device tpu --host 127.0.0.1 --base-port "${BASE_PORT}" --tp "${tp}"
  ) > "${logf}" 2>&1 &
  ACTIVE_SPID=$!

  if ! wait_ports "${BASE_PORT}" "${dp}" "${logf}" "${ACTIVE_SPID}"; then
    cleanup_server
    return 1
  fi

  local urls=""
  local extra_urls=""
  for (( i=0; i<dp; i++ )); do
    local u="http://127.0.0.1:$(( BASE_PORT + i ))"
    [ -n "${urls}" ] && urls="${urls},"
    urls="${urls}${u}"
    if [ "${i}" -gt 0 ]; then
      [ -n "${extra_urls}" ] && extra_urls="${extra_urls},"
      extra_urls="${extra_urls}${u}"
    fi
  done

  local verify_json="${OUT_DIR}/verify_${tag}.json"
  local extra_v_args=()
  [ -n "${extra_urls}" ] && extra_v_args+=(--extra-urls "${extra_urls}")
  [ -n "${CORPUS_REVISION}" ] && extra_v_args+=(--corpus-revision "${CORPUS_REVISION}")
  [ -n "${CALIBRATION_REVISION}" ] && extra_v_args+=(--calibration-revision "${CALIBRATION_REVISION}")

  decisionx verify \
    --base-url "http://127.0.0.1:${BASE_PORT}" \
    "${extra_v_args[@]}" \
    --adapter systemone \
    --model "${model_id}" \
    --precision bf16 \
    --tp "${tp}" \
    --dp "${dp}" \
    --workloads W1,W2,W3 \
    --bundles-per-workload 4 \
    --stress-bundles 2 \
    --calibration-suite "${CALIBRATION_SUITE}" \
    --calibration-limit "${S1MB_LIMIT}" \
    --corpus "${CORPUS}" \
    --tokenizer "${mdir}" \
    --out "${verify_json}"

  local common_bench_args=(
    --base-urls "${urls}"
    --adapter systemone
    --accelerator tpu-v5e
    --physical-chips "${physical_chips}"
    --topology "v5e-${physical_chips}-tp${tp}-dp${dp}"
    --engine flide-torchtpu
    --engine-version "${ENGINE_VERSION}"
    --embedded-engine-version "${FLIDE_VER}"
    --model "${model_id}"
    --precision bf16
    --tp "${tp}"
    --dp "${dp}"
    --min-duration-sec "${MIN_DURATION_SEC}"
    --warmup-requests "${WARMUP_REQUESTS}"
    --trials "${TRIALS}"
    --corpus "${CORPUS}"
    --tokenizer "${mdir}"
    --verify-json "${verify_json}"
    --require-certified
    --out-dir "${OUT_DIR}/${tag}"
  )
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
  sleep 5
}

# OmniJev/OneJev1.6-4B (BF16 certified track; 16 GB HBM fits TP=1 with tuned P_MAX/B_MAX)
run_v5e_config "v5e_onejev4b_bf16_tp1_dp4" "OmniJev/OneJev1.6-4B" "--format onejev" 1 4 "2,2,1" "4,8,16,32" "4,8"     32 128
run_v5e_config "v5e_onejev4b_bf16_tp4"     "OmniJev/OneJev1.6-4B" "--format onejev" 4 1 "2,2,1" "1,2,4,8"   "1,2,4,8"   64 256

# jaredpalmer/kev-27b (BF16 certified track; TP=8 minimum on 16 GB v5e with KV-head replication + headless vocab sharding)
run_v5e_config "v5e_kev27b_bf16_tp8"       "jaredpalmer/kev-27b"  "--format drex --format-arg context=32768" 8 1 "2,4,1" "1,2,4,8" "1,2,4,8" 64 256

echo "Done. Results written to ${OUT_DIR}"
