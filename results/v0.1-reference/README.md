# DecisionX v0.1 Reference Results — Cloud TPU v7x vs. NVIDIA B200 (`Flide` & `vLLM`)

> **Reference Integration Run (`decisionx/v0.1` · RFC v0.5 Empirical Pareto):** All numbers below were produced end-to-end by the `decisionx` CLI against live serving endpoints using identical `builtin-public-prose` workloads (12 synthetic prose paragraphs sliced with exact model tokenization, `0%` cross-request prefix reuse, disjoint warmup vs. measurement datasets, `trials=1`, `32–128` requests/point).
>
> - **Dedicated System-One Decision Models (`jaredpalmer/kev-27b`, `OmniJev/OneJev1.6-4B`):** `159` BF16 operating points meeting every Gate 1 & reliability check (`0` failed requests, `max TVD < 0.02`, `mean TVD < 0.005`, `0` confident top-1 flips, `0` correlated-key stress errors).
> - **Cross-Engine `/v1/systemone` Comparison (`Qwen/Qwen3.5-27B`, Experimental):** `69` operating points comparing `Flide 0.1.22` (B200), `flide-torchtpu 0.1.0` (TPU v7x), `vLLM 0.34.0` (B200, APC ON), and `vllm-torchtpu 0.33.0` (TPU v7x, APC ON, with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922)) on the same checkpoint and `/v1/systemone` protocol.[^qwen]

---

## 1. Verified BF16 Results — `jaredpalmer/kev-27b`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_dark.png">
  <img alt="DecisionX Summary — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto Frontier — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_light.png" width="100%">
</picture>

## 2. Verified BF16 Results — `OmniJev/OneJev1.6-4B`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_dark.png">
  <img alt="DecisionX Summary — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto Frontier — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_light.png" width="100%">
</picture>

## 3. Cross-Engine `/v1/systemone` Comparison — `Qwen/Qwen3.5-27B` (`Flide` vs. `vLLM`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_dark.png">
  <img alt="DecisionX Engine Comparison — Qwen/Qwen3.5-27B (BF16)" src="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto Frontier — Qwen/Qwen3.5-27B (BF16)" src="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_pareto_light.png" width="100%">
</picture>

---

## 4. Per-Chip Throughput, Latency, Exactness & `S1MB` Summary

### Dedicated Decision Models (BF16 — Within Gate 1)[^peaks]

| Model | Accelerator · Engine | Config (100% Chip Active) | W1 Peak / Min p50 | W2 Peak / Min p50 | W3 Peak / Min p50 | Max TVD (all TPs) | `S1MB` (`n=100`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`jaredpalmer/kev-27b`** | `nvidia-b200` · `flide 0.1.22` | `TP=1/2/4` | `86.9` d/s/c (`44.6 ms` TP=4) | `70.2` d/s/c (`114.7 ms` TP=4) | `24.2` d/s/c (`344.3 ms` TP=4) | `0.0128` | **`99.0%`** (Brier `0.0230`) |
| **`jaredpalmer/kev-27b`** | `tpu-v7x` · `flide-torchtpu 0.1.0` | `TP=1 (2xDP/chip)` + `TP=2/4` | `50.1` d/s/c (`122 ms` TP=4) | **`50.6`** d/s/c (`410 ms` TP=4) | **`20.4`** d/s/c (`1012 ms` TP=4) | `0.0124` | **`99.0%`** (Brier `0.0231`) |
| **`OmniJev/OneJev1.6-4B`** | `nvidia-b200` · `flide 0.1.22` | `TP=1` | `399.7` d/s/c (`20.1 ms`) | `314.5` d/s/c (`63.0 ms`) | `103.2` d/s/c (`193.2 ms`) | `0.0085` | **`91.0%`** (Brier `0.1179`) |
| **`OmniJev/OneJev1.6-4B`** | `tpu-v7x` · `flide-torchtpu 0.1.0` | `TP=1 (2xDP/chip)` + `TP=2` | `165.2` d/s/c (`40.8 ms` TP=2) | **`173.4`** d/s/c (`108.8 ms` TP=2) | **`89.6`** d/s/c (`276.8 ms` TP=2) | `0.0079` | **`91.0%`** (Brier `0.1172`) |

### Cross-Engine `/v1/systemone` Comparison (`Qwen/Qwen3.5-27B`, BF16, Experimental)[^qwen]

| Accelerator · Engine | W1 Peak / Min p50 | W2 Peak / Min p50 | W3 Peak / Min p50 | W3 State-Forking Speedup | Smoke Triage (`n=10`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nvidia-b200` · `flide 0.1.22` (`next_token`, `TP=1`) | **`80.7`** d/s/c (`78.6 ms`) | **`64.8`** d/s/c (`245.6 ms`) | **`23.0`** d/s/c (`875 ms`) | **`18.25x`** | `100%` (Brier `0.00001`) |
| `tpu-v7x` · `flide-torchtpu 0.1.0` (`next_token`, `2xDP/chip`) | `42.4` d/s/c (`276.4 ms`) | **`38.7`** d/s/c (`786.0 ms`) | **`20.3`** d/s/c (`1979 ms`) | **`17.99x`** | `100%` (Brier `0.00001`) |
| `nvidia-b200` · `vllm 0.34.0` (APC ON, `TP=1`) | `48.5` d/s/c (`154.5 ms`) | `20.8` d/s/c (`839.5 ms`) | `14.8` d/s/c (`1889 ms`) | `1.13x` | `100%` (Brier `0.00001`) |
| `tpu-v7x` · `vllm-torchtpu 0.33.0` (APC ON, `TP=2 DP=4`) | `19.7` d/s/c (`224.1 ms`) | `9.05` d/s/c (`889.8 ms`) | `3.62` d/s/c (`2212 ms`) | `1.90x`[^fork] | `100%` (Brier `0.00001`) |

See [CALIBRATION.md](./CALIBRATION.md) (`builtin-triage-10` smoke + state-forking details) and [summary.csv](./summary.csv) (`228` operating points).

---

## 5. Key Empirical Takeaways

1. **Exact state forking vs. prefix-cached `vLLM` (`Qwen/Qwen3.5-27B`, experimental):**[^qwen] On NVIDIA B200, `Flide 0.1.22` runs at **`1.67x`** (W1), **`3.11x`** (W2), and **`1.56x`** (W3) over `vLLM 0.34.0` (APC ON). On Cloud TPU v7x, `flide-torchtpu` runs at **`2.15x`** (W1), **`4.28x`** (W2), and **`5.60x`** (W3) over `vllm-torchtpu 0.33.0` (APC ON) — and **`1.86x`** (W2) / **`1.37x`** (W3) over B200 `vLLM 0.34.0` per chip.
2. **TPU v7x reaches `84–87%` of NVIDIA B200 per-chip throughput on long-context W3 (16k/20Q):** Powered by `flide-torchtpu`'s custom `256x512` GQA-shared Pallas block-sparse fork-attention kernel (`9.53x` faster than `jax.lax.scan` at `T=8192`, `4.42x` at `T=20480`) and `vllm-torchtpu` Pallas GDN v3, TPU v7x delivers **`20.4` vs. `24.2` dec/s/chip** on `kev-27b` (`84%`) and **`89.6` vs. `103.2` dec/s/chip** on `OneJev1.6-4B` (`87%`).
3. **Dual-TensorCore v7x Pareto trade-off (`TP=1 (2xDP/chip)` vs. `TP=2/4`):** Packing two replicas per physical TPU v7x chip (`TP=1 DP=8` across 4 chips, zero idle TensorCores) maximizes per-chip throughput (`+15%` on `OneJev1.6-4B` and `+8%` on `kev-27b` over `TP=2` on W3), while `TP=2` / `TP=4` pools TensorCore bandwidth to cut p50 latency by `33–56%`.
4. **Cross-silicon numerical parity (`S1MB n=100`):** With `flide 0.1.22` on B200 and `flide-torchtpu 0.1.0` on `flide 0.1.22` on TPU v7x, `kev-27b` BF16 produces **`99.0%` acc / `0.0231` Brier** on TPU v7x vs. **`99.0%` acc / `0.0230` Brier** on B200; `OneJev1.6-4B` BF16 produces **`91.0%` acc / `0.1172` Brier** on TPU v7x vs. **`91.0%` acc / `0.1179` Brier** on B200.
5. **Gate 1 catches live dynamic-FP8 drift identically on both accelerators:** On `OneJev1.6-4B` FP8, both TPU v7x (`max TVD = 0.0277`) and B200 (`max TVD = 0.0321`) sit above the `0.02` Gate 1 threshold and remain separate from the verified BF16 frontier.

[^peaks]: Peak throughput bars/cells, min-p50 cells, and Pareto curves are closed-loop (`c >= DP` for Pareto); open-loop arrival sweeps remain in [summary.csv](./summary.csv). TPU v7x runs used `flide-tpu serve-dist`. **Known v0.1 limitations (v0.2 backlog):** sweep-embedded certification used `builtin-triage-10` smoke calibration (full `S1MB n=100` was run via `decisionx verify`), v0.1 reference sweeps warmed up before the first concurrency level per workload (updated to per-level warmup in the harness), and points ran `trials=1` without a multi-trial BF16 noise-floor study.
[^qwen]: Experimental cross-engine track: all four `Qwen/Qwen3.5-27B` `/v1/systemone` stacks measured bundled-vs-isolated `max TVD` of `0.023–0.061` (above the `0.02` Gate 1 threshold; see [CALIBRATION.md](./CALIBRATION.md)) with `100%` `builtin-triage-10` smoke accuracy. Parallelism layouts and sweep caps differed (`vllm-torchtpu` ran `TP=2 DP=4` with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922) vs. `flide-torchtpu` `TP=1 DP=8`; B200 `vLLM` was swept to `c=16` vs. `c=32` on Flide).
[^fork]: Bench-embedded W3 state-forking from [CALIBRATION.md](./CALIBRATION.md) (`1.90x`; standalone `decisionx verify` measured `0.60x`). With APC enabled, sequential isolated `Q=1` calls hit vLLM's prefix cache.

---

## 6. Reproducing These Runs

- **NVIDIA B200 (`OmniJev/Flide`):** `OUT_DIR=./results/b200 ./tests/integration/run_gpu_b200.sh`
- **Cloud TPU v7x (`Flide` + `flide-torchtpu`):** `OUT_DIR=./results/tpu_v7x ./tests/integration/run_tpu_v7x.sh`
- **Plot:** `decisionx plot --input-dir ./results --out-dir ./report`
