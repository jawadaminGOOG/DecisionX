# DecisionX v0.1 Reference Results — Cloud TPU v7x vs. NVIDIA B200 (`Flide` & `vLLM`)

> **Reference Integration Run (`decisionx/v0.1` · RFC v0.5 Empirical Pareto):** All numbers below were produced end-to-end by the `decisionx` CLI against live serving endpoints using identical public prose workloads (`0%` cross-request prefix reuse, exact model tokenization, strictly disjoint warmup vs. measurement datasets).
>
> - **Dedicated System-One Decision Models (`jaredpalmer/kev-27b`, `OmniJev/OneJev1.6-4B`):** `159` verified BF16 operating points passing every hard gate (`0` failed requests, `max TVD < 0.02`, `mean TVD < 0.005`, `0` confident top-1 flips, `0` correlated-key stress failures).
> - **Cross-Engine `/v1/systemone` Comparison (`Qwen/Qwen3.5-27B`):** `69` operating points comparing `Flide 0.1.22` (B200), `flide-torchtpu 0.1.0` (TPU v7x), `vLLM 0.34.0` (B200, APC ON), and `vllm-torchtpu 0.33.0` (TPU v7x, APC ON, with explicit `logprob_token_ids` gather support) on the exact same checkpoint and `/v1/systemone` protocol.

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

### Dedicated Decision Models (BF16 — All Gate 1 PASS)

| Model | Accelerator · Engine | Config (100% Chip Active) | W1 Peak / Min p50 | W2 Peak / Min p50 | W3 Peak / Min p50 | Max / Mean TVD | `S1MB` (`n=100`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`jaredpalmer/kev-27b`** | `nvidia-b200` · `flide 0.1.22` | `TP=1/2/4` | `86.9` d/s/c (`78.4 ms`) | `70.2` d/s/c (`232.4 ms`) | `24.2` d/s/c (`854 ms`) | `0.0112 / 0.0015` (**PASS**) | **`99.0%`** (Brier `0.0230`) |
| **`jaredpalmer/kev-27b`** | `tpu-v7x` · `flide-torchtpu 0.1.0` | `TP=1 (2xDP/chip)` + `TP=2/4` | `49.9` d/s/c (`122 ms` TP=4) | **`52.4`** d/s/c (`396 ms` TP=4) | **`20.4`** d/s/c (`1050 ms` TP=2) | `0.0077 / 0.0012` (**PASS**) | **`99.0%`** (Brier `0.0231`) |
| **`OmniJev/OneJev1.6-4B`** | `nvidia-b200` · `flide 0.1.22` | `TP=1` | `405.1` d/s/c (`20.1 ms`) | `323.6` d/s/c (`63.0 ms`) | `103.2` d/s/c (`193.2 ms`) | `0.0085 / 0.0012` (**PASS**) | **`91.0%`** (Brier `0.1179`) |
| **`OmniJev/OneJev1.6-4B`** | `tpu-v7x` · `flide-torchtpu 0.1.0` | `TP=1 (2xDP/chip)` + `TP=2` | `165.2` d/s/c (`40.8 ms` TP=2) | **`221.6`** d/s/c (`108.8 ms` TP=2) | **`89.6`** d/s/c (`276.8 ms` TP=2) | `0.0063 / 0.0012` (**PASS**) | **`91.0%`** (Brier `0.1172`) |

### Cross-Engine `/v1/systemone` Comparison (`Qwen/Qwen3.5-27B`, BF16)

| Accelerator · Engine | W1 Peak / Min p50 | W2 Peak / Min p50 | W3 Peak / Min p50 | W3 State-Forking Speedup | Built-in Triage (`n=10`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nvidia-b200` · `flide 0.1.22` (`next_token`) | **`80.7`** d/s/c (`78.6 ms`) | **`64.8`** d/s/c (`245.6 ms`) | **`23.0`** d/s/c (`875 ms`) | **`18.25x`** (`104.7%` eff) | `100%` (Brier `0.00001`) |
| `tpu-v7x` · `flide-torchtpu 0.1.0` (`next_token`, `2xDP/chip`) | `42.4` d/s/c (`276.4 ms`) | **`38.7`** d/s/c (`786.0 ms`) | **`20.3`** d/s/c (`1979 ms`) | **`17.99x`** (`103.2%` eff) | `100%` (Brier `0.00001`) |
| `nvidia-b200` · `vllm 0.34.0` (APC ON, `TP=1`) | `48.5` d/s/c (`154.5 ms`) | `20.8` d/s/c (`839.5 ms`) | `14.8` d/s/c (`1889 ms`) | `1.13x` (`6.5%` eff) | `100%` (Brier `0.00001`) |
| `tpu-v7x` · `vllm-torchtpu 0.33.0` (APC ON, `TP=2 DP=4`)\* | `19.7` d/s/c (`224.1 ms`) | `9.05` d/s/c (`889.8 ms`) | `3.62` d/s/c (`2212 ms`) | `0.60x` (`3.4%` eff) | `100%` (Brier `0.00001`) |

\*`vllm-torchtpu 0.33.0` run with our `SamplingParams.logprob_token_ids` gather fix (`feat/logprob-token-ids`) enabling `/v1/systemone` under default `--async-scheduling`. See [CALIBRATION.md](./CALIBRATION.md) and [summary.csv](./summary.csv) for full per-point data (`228` total harvested operating points).

---

## 5. Key Empirical Takeaways

1. **Exact state forking beats prefix-cached `vLLM` by up to `3.11x` on NVIDIA B200 and `5.61x` on Cloud TPU v7x — and TPU v7x `flide-torchtpu` beats B200 `vLLM 0.34.0` per chip on W2 (`1.86x`) and W3 (`1.37x`):** On `Qwen/Qwen3.5-27B`, `Flide 0.1.22` achieves **`18.25x`** W3 state-forking speedup (`104.7%` of theoretical token-work reduction) and `flide-torchtpu` achieves **`17.99x`** (`103.2%`), compared to `1.13x` on B200 `vLLM 0.34.0` and `0.60x` on TPU v7x `vllm-torchtpu 0.33.0` (APC ON). On identical TPU v7x chips, `flide-torchtpu` beats `vllm-torchtpu` by **`2.15x`** (W1), **`4.28x`** (W2), and **`5.61x`** (W3).
2. **TPU v7x reaches `84–87%` of NVIDIA B200 per-chip throughput on long-context W3 (16k/20Q):** Powered by `flide-torchtpu`'s custom `256x512` GQA-shared Pallas block-sparse fork-attention kernel (`9.53x` faster than `jax.lax.scan` at `T=8192`, `4.42x` at `T=20480`) and `vllm-torchtpu` Pallas GDN v3, TPU v7x delivers **`20.4` vs. `24.2` dec/s/chip** on `kev-27b` (`84%`) and **`89.6` vs. `103.2` dec/s/chip** on `OneJev1.6-4B` (`87%`, `100.4` vs `112.0` FP8 = `90%`).
3. **Dual-TensorCore v7x Pareto trade-off (`TP=1 (2xDP/chip)` vs. `TP=2/4`):** Packing two replicas per physical TPU v7x chip (`TP=1 DP=8` across 4 chips, zero idle TensorCores) maximizes per-chip throughput (`+15%` over `TP=2` on W3), while `TP=2` / `TP=4` pools TensorCore bandwidth to cut p50 latency by `32–40%`.
4. **Cross-silicon numerical parity (`S1MB n=100`):** `kev-27b` BF16 produces **`99.0%` acc / `0.0231` Brier** on TPU v7x vs. **`99.0%` acc / `0.0230` Brier** on B200; `OneJev1.6-4B` BF16 produces **`91.0%` acc / `0.1172` Brier** on TPU v7x vs. **`91.0%` acc / `0.1179` Brier** on B200.
5. **Gate 1 catches live dynamic-FP8 drift identically on both accelerators:** On `OneJev1.6-4B` FP8, both TPU v7x (`max TVD = 0.0277`) and B200 (`max TVD = 0.0321`) exceed the `0.02` Gate 1 threshold and are automatically excluded from the certified BF16 frontier.

---

## 6. Reproducing These Runs

- **NVIDIA B200 (`OmniJev/Flide`):** `OUT_DIR=./results/b200 ./tests/integration/run_gpu_b200.sh`
- **Cloud TPU v7x (`Flide` + `flide-torchtpu`):** `OUT_DIR=./results/tpu_v7x ./tests/integration/run_tpu_v7x.sh`
- **Plot:** `decisionx plot --input-dir ./results --out-dir ./report`
