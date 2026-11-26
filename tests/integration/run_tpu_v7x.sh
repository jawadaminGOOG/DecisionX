#!/usr/bin/env bash
# DecisionX v1 Integration Test — Cloud TPU v7x (Ironwood) via Flide + flide-torchtpu.
#
# Runs Gate 1 (same-precision bundled-vs-isolated TVD < 0.02), Gate 2 (S1MB calibration),
# and W1/W2/W3 closed-loop + open-loop Online sweeps across OmniJev/OneJev1.6-4B and
# jaredpalmer/kev-27b (BF16 and FP8; TP=1 DP=8, TP=2, TP=4).
#
# Prerequisites:
#   - TorchTPU environment with `flide`, `flide-torchtpu`, and `decisionx` installed:
#       pip install --no-deps flide flide-torchtpu decisionx
#
# Usage:
#   OUT_DIR=./results/tpu_v7x ./tests/integration/run_tpu_v7x.sh
set -euo pipefail

OUT_DIR="${OUT_DIR:-./decisionx_results/tpu_v7x}"
ENGINE_VERSION="${ENGINE_VERSION:-0.1.0}"
BASE_PORT="${BASE_PORT:-8008}"
MIN_REQUESTS="${MIN_REQUESTS:-32}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-2}"
CORPUS="${CORPUS:-builtin-public-prose}"
CALIBRATION_SUITE="${CALIBRATION_SUITE:-builtin-triage-10}"
S1MB_LIMIT="${S1MB_LIMIT:-100}"
FLIDE_TPU_FLAT_LADDER="${FLIDE_TPU_FLAT_LADDER:-1024,2048,4096,8192,20480}"

mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs"

wait_ports() {
  local base_port="$1"
  local count="$2"
  local logf="$3"
  local spid="$4"
  for (( i=0; i<count; i++ )); do
    local p=$(( base_port + i ))
    local ok=0
    for _ in $(seq 1 360); do
      if curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1; then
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
      echo "ERROR: flide-tpu timed out waiting for port ${p}" >&2
      tail -n 60 "${logf}" >&2 || true
      return 1
    fi
  done
}

run_tpu_config() {
  local tag="$1"
  local model_id="$2"
  local fmt_args="$3"
  local quant="$4"
  local tp="$5"
  local dp="$6"
  local nproc="$7"
  local topo="$8"
  local chips="$9"
  local concs="${10}"
  local do_s1mb="${11}"
  local online_rates="${12}"

  echo "=== [${tag}] model=${model_id} quant=${quant:-bf16} TP=${tp} DP=${dp} chips=${chips} ==="
  local mdir
  mdir="$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('${model_id}'))")"

  local sb=""
  for (( i=0; i<nproc; i++ )); do
    [ -n "${sb}" ] && sb="${sb},"
    sb="${sb}localhost:$(( 8070 + i ))"
  done

  local logf="${OUT_DIR}/logs/${tag}.log"
  local q_flag=""
  [ -n "${quant}" ] && q_flag="--quantize ${quant}"

  (
    unset JOB_COMPLETION_INDEX TPU_WORKER_HOSTNAMES || true
    export TORCH_TPU_TOPOLOGY="${topo}"
    export TORCH_TPU_SLICEBUILDER_ADDRESSES="${sb}"
    export ALLOW_MULTIPLE_LIBTPU_LOAD=1
    export FLIDE_BACKEND="tpu"
    export FLIDE_TPU_FLAT_LADDER="${FLIDE_TPU_FLAT_LADDER}"
    exec python3 -m torch.distributed.run \
      --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29500 \
      --nproc_per_node="${nproc}" \
      -m flide_torchtpu.cli serve-dist \
      --model "${mdir}" --name "${model_id}" ${fmt_args} ${q_flag} \
      --device tpu --host 127.0.0.1 --base-port "${BASE_PORT}" --tp "${tp}"
  ) > "${logf}" 2>&1 &
  local spid=$!
  trap 'kill "${spid}" 2>/dev/null || true' RETURN

  if ! wait_ports "${BASE_PORT}" "${dp}" "${logf}" "${spid}"; then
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

  local prec="${quant:-bf16}"
  local extra_v_flag=""
  [ -n "${extra_urls}" ] && extra_v_flag="--extra-urls ${extra_urls}"

  if [ "${do_s1mb}" = "1" ]; then
    decisionx verify \
      --base-url "http://127.0.0.1:${BASE_PORT}" \
      ${extra_v_flag} \
      --adapter systemone \
      --model "${model_id}" \
      --workloads W1,W2,W3 \
      --bundles-per-workload 4 \
      --stress-bundles 2 \
      --calibration-suite hotchpotch/S1MB-english-v1 \
      --calibration-limit "${S1MB_LIMIT}" \
      --corpus "${CORPUS}" \
      --tokenizer "${mdir}" \
      --out "${OUT_DIR}/verify_${tag}_s1mb.json"
  fi

  decisionx bench \
    --base-urls "${urls}" \
    --adapter systemone \
    --accelerator tpu-v7x \
    --physical-chips "${chips}" \
    --topology "2x2x1-tp${tp}-dp${dp}" \
    --engine flide-torchtpu \
    --engine-version "${ENGINE_VERSION}" \
    --model "${model_id}" \
    --precision "${prec}" \
    --tp "${tp}" \
    --dp "${dp}" \
    --workloads W1,W2,W3 \
    --conc-list "${concs}" \
    --min-requests "${MIN_REQUESTS}" \
    --warmup-requests "${WARMUP_REQUESTS}" \
    --verify-bundles 4 \
    --corpus "${CORPUS}" \
    --tokenizer "${mdir}" \
    --calibration-suite "${CALIBRATION_SUITE}" \
    --out-dir "${OUT_DIR}/${tag}"

  if [ -n "${online_rates}" ]; then
    decisionx bench \
      --base-urls "${urls}" \
      --adapter systemone \
      --accelerator tpu-v7x \
      --physical-chips "${chips}" \
      --topology "2x2x1-tp${tp}-dp${dp}" \
      --engine flide-torchtpu \
      --engine-version "${ENGINE_VERSION}" \
      --model "${model_id}" \
      --precision "${prec}" \
      --tp "${tp}" \
      --dp "${dp}" \
      --workloads W1,W2 \
      --arrival-rates "${online_rates}" \
      --min-requests "${MIN_REQUESTS}" \
      --min-duration-sec 10 \
      --warmup-requests "${WARMUP_REQUESTS}" \
      --verify-bundles 2 \
      --corpus "${CORPUS}" \
      --tokenizer "${mdir}" \
      --calibration-suite "${CALIBRATION_SUITE}" \
      --out-dir "${OUT_DIR}/${tag}_online"
  fi

  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  trap - RETURN
  sleep 5
}

# OmniJev/OneJev1.6-4B
run_tpu_config "v7x_onejev4b_bf16_tp1_dp8" "OmniJev/OneJev1.6-4B" "--format onejev" ""    1 8 8 "2,2,1,2" "4.0" "1,2,4,8,16,32" 1 "20,40,80"
run_tpu_config "v7x_onejev4b_bf16_tp2"     "OmniJev/OneJev1.6-4B" "--format onejev" ""    2 1 2 "1,1,1,2" "1.0" "1,2,4,8"       0 ""
run_tpu_config "v7x_onejev4b_fp8_tp1_dp8"  "OmniJev/OneJev1.6-4B" "--format onejev" "fp8" 1 8 8 "2,2,1,2" "4.0" "1,2,4,8,16,32" 1 ""

# jaredpalmer/kev-27b
run_tpu_config "v7x_kev27b_bf16_tp1_dp8"   "jaredpalmer/kev-27b" "--format drex --format-arg context=32768" ""    1 8 8 "2,2,1,2" "4.0" "1,2,4,8,16,32" 1 "5,10,20"
run_tpu_config "v7x_kev27b_bf16_tp2"       "jaredpalmer/kev-27b" "--format drex --format-arg context=32768" ""    2 1 2 "1,1,1,2" "1.0" "1,2,4,8"       0 ""
run_tpu_config "v7x_kev27b_bf16_tp4"       "jaredpalmer/kev-27b" "--format drex --format-arg context=32768" ""    4 1 4 "1,2,1,2" "2.0" "1,2,4,8"       0 ""
run_tpu_config "v7x_kev27b_fp8_tp1_dp8"    "jaredpalmer/kev-27b" "--format drex --format-arg context=32768" "fp8" 1 8 8 "2,2,1,2" "4.0" "1,2,4,8,16,32" 1 ""

echo "Done. Results written to ${OUT_DIR}"
