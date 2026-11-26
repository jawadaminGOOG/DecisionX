# DecisionX v0.1 Reference Results — NVIDIA B200 vs. Cloud TPU v7x

> **Reference Integration Run (`decisionx/v0.1`):** All numbers below were produced end-to-end by the `decisionx` v1 CLI against live serving endpoints using identical public prose workloads (`0%` cross-request prefix reuse, `seed=42`, exact model tokenization). Every configuration plotted on the primary Pareto frontier strictly passes both hard gates: **`0` failed requests** and **same-precision bundled-vs-isolated `max TVD < 0.01`**.

## 1. Verified BF16 Pareto Frontier (`jaredpalmer/kev-27b`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_dark.png">
  <img alt="DecisionX Pareto Frontier — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_light.png" width="100%">
</picture>

## 2. Verified BF16 Pareto Frontier (`OmniJev/OneJev1.6-4B`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_dark.png">
  <img alt="DecisionX Pareto Frontier — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_light.png" width="100%">
</picture>

## 3. Companion Calibration & Exactness Table

### Built-in Triage Suite (`builtin-triage-10`) & Gate 1 Exactness

See [CALIBRATION.md](./CALIBRATION.md) and [summary.csv](./summary.csv) for full Gate-1-verified metrics.

### Public S1MB Generalization Check (`hotchpotch/S1MB-english-v1`, `n=100`, `contextual-noul` + `contextual-choice`)

| Model | Precision | Accelerator | Engine | Gate 1 Max TVD (`< 0.01`) | S1MB Accuracy | S1MB Brier | S1MB ECE | Acc @ `p>=0.9` | ConfErr @ `p>=0.9` |
| :--- | :---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.21` | `0.00678` (**PASS**) | `96.0%` | `0.03425` | `0.0569` | `100.0%` | `0.00%` |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.21` | `0.00718` (**PASS**) | `99.0%` | `0.00944` | `0.0342` | `100.0%` | `0.00%` |
| `jaredpalmer/kev-27b` | `fp8` | `nvidia-b200` | `flide 0.1.21` | `0.03610` (**FAIL**) | `99.0%` | `0.00944` | `0.0342` | `100.0%` | `0.00%` |

## 4. Key Empirical Takeaways

1. **Cross-silicon numerical fidelity:** `jaredpalmer/kev-27b` (BF16) produces near-identical calibration on completely different hardware and serving stacks — `Brier = 0.00014 / ECE = 0.0096` on NVIDIA B200 (`flide`) vs. `Brier = 0.00015 / ECE = 0.0097` on Cloud TPU v7x (`torchtpu-systemone`), with both passing Gate 1 (`max_tvd < 0.01`).
2. **Gate 1 catches real FP8 & high-TP reduction drift:**
   - Dynamic per-token FP8 (`flide --quantize fp8`, 1× B200) boosted throughput by **+18–20%** (`103.7` vs. `86.4 dec/s/chip` on `W1`, `82.8` vs. `69.9` on `W2`), while Gate 1 automatically flagged **`max_tvd = 0.0361`** (`> 0.01`) between bundled and isolated calls and excluded FP8 from the verified BF16 frontier.
   - Multi-way BF16 reduction-order drift also appeared right above the `0.01` threshold on B200 `TP=4` (`max_tvd = 0.0133`) and TPU v7x `TP=1 DP=8` (`max_tvd = 0.0133`, `W1 = 35.4 dec/s/chip @ p95=287 ms` at `c=8` knee; `W2 = 31.4 dec/s/chip @ p95=968 ms`) and TPU v7x `TP=4` (`0.0086` on prose, `0.0236` under correlated repeated-key stress; `W1 = 14.1 dec/s/chip @ p95=181 ms`). All non-passing runs are excluded from the verified charts by default (`decisionx plot`) and remain inspectable via `decisionx plot --include-failed-gates`.
3. **Engine maturity gap exposed clearly:** Comparing `flide` (fused CUDA state-forking + packed continuous batching) against a standalone TorchTPU reference server (`torchtpu-systemone`, single-request XLA buckets without fused Pallas GDN/state-forking) quantifies the exact serving-engine headroom on TPU v7x — motivating a native pluggable `AcceleratorBackend` + TorchTPU backend for `Flide` in the next wave.

## 5. Reproducing These Runs

- **NVIDIA B200 (`OmniJev/Flide`):** `OUT_DIR=./results/b200 ./tests/integration/run_gpu_b200.sh`
- **Cloud TPU v7x (`TorchTPU`):** `SERVER_SCRIPT=/path/to/kev27b_tpu_server.py OUT_DIR=./results/tpu_v7x ./tests/integration/run_tpu_v7x.sh`
- **Plot:** `decisionx plot --input-dir ./results --out-dir ./report`
