# DecisionX v0.1 Reference Results — NVIDIA B200 vs. Cloud TPU v7x

> **Reference Integration Run (`decisionx/v0.1` · RFC v0.5 Empirical Pareto):** All numbers below were produced end-to-end by the `decisionx` CLI against live serving endpoints using identical public prose workloads (`0%` cross-request prefix reuse, exact model tokenization). Every point plotted on the primary empirical Pareto frontier strictly passes the v0.5 BF16-calibrated hard gates (**`0` failed requests**, **`max TVD < 0.02`**, **`mean TVD < 0.005`**, **`0` confident top-1 flips**, and **`0` correlated-key stress failures**).

## 1. Verified BF16 Empirical Pareto Frontier (`jaredpalmer/kev-27b`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_dark.png">
  <img alt="DecisionX Empirical Pareto Frontier — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_light.png" width="100%">
</picture>

## 2. Verified BF16 Empirical Pareto Frontier (`OmniJev/OneJev1.6-4B`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_dark.png">
  <img alt="DecisionX Empirical Pareto Frontier — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_light.png" width="100%">
</picture>

## 3. Complete Gate 1 Exactness & Gate 2 Calibration Breakdown

### Per-Configuration Exactness & Calibration Summary

| Model | Precision | Accelerator | Engine | Config | Max / Mean TVD | Top-1 Flips | Gate 1 (`<0.02 / <0.005`) | Built-in Triage (`n=10`) | S1MB (`n=100`) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.21` | `TP=1 DP=1` | `0.00678 / 0.00156` | `0` | **PASS** | `100%` (Brier `0.00117`) | `96.0%` (Brier `0.03425`, `0%` ConfErr) |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.21` | `TP=1 DP=1` | `0.00718 / 0.00125` | `0` | **PASS** | `100%` (Brier `0.00014`) | `99.0%` (Brier `0.00944`, `0%` ConfErr) |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.21` | `TP=2 DP=1` | `0.00616 / 0.00140` | `0` | **PASS** | `100%` (Brier `0.00014`) | — |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.21` | `TP=4 DP=1` | `0.01333 / 0.00229` | `0` | **PASS** | `100%` (Brier `0.00015`) | — |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `torchtpu-systemone` | `TP=1 DP=8` | `0.01330 / 0.00216` | `0` | **PASS** | `100%` (Brier `0.00014`) | — |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `torchtpu-systemone` | `TP=2 DP=1` | `0.00820 / 0.00200` | `0` | **PASS** | `100%` (Brier `0.00015`) | — |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `torchtpu-systemone` | `TP=4 DP=1` | `0.02356` (stress) | `0` | **FAIL** | `100%` (Brier `0.00014`) | — |
| `jaredpalmer/kev-27b` | `fp8` | `nvidia-b200` | `flide 0.1.21` | `TP=1 DP=1` | `0.03610 / 0.00529` | `0` | **FAIL** | `100%` (Brier `0.00014`) | `99.0%` (Brier `0.00944`, `0%` ConfErr) |

See [CALIBRATION.md](./CALIBRATION.md) and [summary.csv](./summary.csv) for full per-point data (`81` verified operating points plotted; `18` FP8 points excluded by Gate 1).

## 4. Key Empirical Takeaways

1. **Dynamic batching shifts the empirical frontier well past `c = DP`:** On 1× NVIDIA B200 (`flide 0.1.21`, `DP=1`), continuous cross-request batching lifted throughput by **+36% on `kev-27b`** (`63.6 → 86.4 dec/s/chip` on `W1`) and **+62% on `OneJev1.6-4B`** (`247.8 → 401.4 dec/s/chip`), validating DecisionX v0.5's empirical non-dominated Pareto extraction across all `(TP, DP, c)` points.
2. **Cross-silicon numerical parity:** `jaredpalmer/kev-27b` (BF16) produces near-identical calibration across completely different hardware and serving engines — `Brier = 0.00014 / ECE = 0.0096` on both NVIDIA B200 (`flide`) and Cloud TPU v7x (`torchtpu-systemone`), with matching `~0.0013–0.0023` mean TVD across all BF16 configs.
3. **Gate 1 catches live FP8 drift automatically:** Dynamic per-token FP8 (`flide --quantize fp8`, 1× B200) boosted throughput by **+18–20%** (`103.7` vs. `86.4 dec/s/chip` on `W1`, `82.8` vs. `69.9` on `W2`), while Gate 1 automatically caught **`max TVD = 0.0361 / mean TVD = 0.0053`** and excluded it from the verified frontier.
4. **Serving-engine maturity gap on TPU v7x:** On NVIDIA B200, these numbers reflect upstream `OmniJev/Flide 0.1.21` (fused CUDA state-forking + packed continuous batching). On Cloud TPU v7x, these numbers reflect a standalone pure-PyTorch reference server (`torchtpu-systemone`: lockstep `batch=1` per TensorCore, no cross-request continuous batching, unrolled Python GDN chunk loop causing `W3` 16k to exceed cold compile limits). Bringing a native TorchTPU + Pallas GDN backend plugin directly into `Flide` (Wave 2) is the clearest path to closing this serving-engine gap across all 27+ System-One model families.

## 5. Reproducing These Runs

- **NVIDIA B200 (`OmniJev/Flide`):** `OUT_DIR=./results/b200 ./tests/integration/run_gpu_b200.sh`
- **Cloud TPU v7x (`TorchTPU`):** `SERVER_SCRIPT=/path/to/kev27b_tpu_server.py OUT_DIR=./results/tpu_v7x ./tests/integration/run_tpu_v7x.sh`
- **Plot:** `decisionx plot --input-dir ./results --out-dir ./report`
