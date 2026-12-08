# DecisionX v0.3 Reference Results — Cloud TPU v5e vs. NVIDIA L4 & A100-40GB (`Flide 0.2.3`)

> **Certified Integration Run (`decisionx/v0.2` · 3-Trial Closed-Loop Sweeps):** All numbers below were produced end-to-end by the `decisionx` CLI against live serving endpoints locked to **`flide==0.2.3`** (with **`flide-torchtpu==0.3.0`** on Cloud TPU v5e-8) using `HuggingFaceFW/fineweb-edu:sample-10BT` sliced with exact model tokenization, `0%` cross-request prefix reuse, `trials=3`, `min_duration_sec=20`, and `min_requests=24` (`16` on W3) — **`282` certified trial points across 8 configurations with independent per-`(model, tp, dp, precision)` Gate 1 + `S1MB (n=100)` verification**.
>
> **Disclosure:** On `v5e_onejev4b_bf16_tp1_dp4` W3 (`P_MAX=32, B_MAX=128`), `c=4` and `c=8` passed with `0` failed requests (`49/49`, certified), while `c=16` (`60/61`) and `c=24` (`72/76`) dropped 1–4 requests under `B_MAX=128` (`experimental`, excluded from this certified dataset; [`tests/integration/run_tpu_v5e.sh`](../../tests/integration/run_tpu_v5e.sh) caps `TP=1 DP=4` W3 at `c=4,8`).

---

## 1. BF16 Results — `jaredpalmer/kev-27b`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_dark.png">
  <img alt="DecisionX Summary — jaredpalmer/kev-27b (BF16, TPU v5e vs L4 & A100-40GB)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto Frontier — jaredpalmer/kev-27b (BF16, TPU v5e vs L4 & A100-40GB)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_light.png" width="100%">
</picture>

## 2. BF16 Results — `OmniJev/OneJev1.6-4B`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_dark.png">
  <img alt="DecisionX Summary — OmniJev/OneJev1.6-4B (BF16, TPU v5e vs L4 & A100-40GB)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto Frontier — OmniJev/OneJev1.6-4B (BF16, TPU v5e vs L4 & A100-40GB)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_light.png" width="100%">
</picture>

---

## 3. Per-Chip Throughput, Cost Efficiency & `S1MB` Summary

All throughput and single-request latency values below are **medians across 3 independent trials** (`trials=3`, closed-loop sweeps). On-demand list pricing used for `dec/$`: TPU v5e `$1.20/chip-hr`, NVIDIA L4 `$0.80/GPU-hr`, NVIDIA A100-40GB `$3.67/GPU-hr`.

| Model (BF16) | Accelerator · Engine | Layout | W1 Peak (`dec/$`) | W2 Peak (`dec/$`) | W3 Peak (`dec/$`) | W3 Low-c `p50` | Max TVD | `S1MB (n=100)` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OmniJev/OneJev1.6-4B`** | `tpu-v5e` · `flide-torchtpu 0.3.0` | `TP=1 DP=4` | `28.96` (`86.9k`) | **`29.73` (`89.2k`)** | **`10.96` (`32.9k`)** | `1.52 s` | `0.00855` | **`91.0%`** (`0.06325`) |
| **`OmniJev/OneJev1.6-4B`** | `tpu-v5e` · `flide-torchtpu 0.3.0` | `TP=4 DP=1` | `19.65` (`58.9k`) | `18.69` (`56.1k`) | `9.10` (`27.3k`) | **`575 ms`** | `0.00829` | **`91.0%`** (`0.06318`) |
| **`OmniJev/OneJev1.6-4B`** | `nvidia-l4` · `flide 0.2.3` | `TP=1` | `20.07` (`90.3k`) | `16.05` (`72.2k`) | `5.91` (`26.6k`) | `3.40 s` | `0.01230` | **`91.0%`** (`0.06323`) |
| **`OmniJev/OneJev1.6-4B`** | `nvidia-a100-40gb` · `flide 0.2.3` | `TP=1` | **`90.66`** (`88.9k`) | **`75.85`** (`74.4k`) | **`24.11`** (`23.7k`) | `844 ms` | `0.00619` | **`91.0%`** (`0.06325`) |
| **`jaredpalmer/kev-27b`** | `tpu-v5e` · `flide-torchtpu 0.3.0` | `TP=8` (`v5litepod-8`) | `3.96` (`11.9k`) | `3.31` (`9.9k`) | `1.52` (**`4,548`**) | `1.71 s` | `0.01446` | **`99.0%`** (`0.01487`) |
| **`jaredpalmer/kev-27b`** | `nvidia-l4` · `flide 0.2.3` | `TP=4` | `1.60` (`7.2k`) | `1.32` (`6.0k`) | `0.49` (`2,192`) | `10.33 s` | `0.01416` | **`99.0%`** (`0.01477`) |
| **`jaredpalmer/kev-27b`** | `nvidia-a100-40gb` · `flide 0.2.3` | `TP=2` | **`15.85` (`15.5k`)** | **`12.97` (`12.7k`)** | **`4.41`** (`4,329`) | `2.33 s` | `0.01040` | **`99.0%`** (`0.01486`) |
| **`jaredpalmer/kev-27b`** | `nvidia-a100-40gb` · `flide 0.2.3` | `TP=4` | `13.17` (`12.9k`) | `11.13` (`10.9k`) | `3.76` (`3,692`) | **`1.39 s`** | `0.01880` | **`99.0%`** (`0.01490`) |

See [CALIBRATION.md](./CALIBRATION.md) and [summary.csv](./summary.csv) (`282` certified trial points).

---

## 4. Key Empirical Takeaways & TPU v5e Kernel Verification

1. **TPU v5e is #1 on `dec/$` for long-context W2/W3:** On `OneJev1.6-4B`, TPU v5e `TP=1 DP=4` beats NVIDIA L4 by **+23% (W2)** / **+24% (W3)** `dec/$` (`2.24×` lower W3 latency) and beats A100-40GB by **+20% (W2)** / **+39% (W3)** `dec/$`. On `kev-27b` W3, TPU v5e `TP=8` beats 4× L4 `TP=4` by **3.10×/chip (`6.05×` lower latency, `2.07×` `dec/$`)**, beats A100-40GB `TP=4` by **+23% `dec/$`**, and beats A100-40GB `TP=2` by **+5% `dec/$` at 27% lower latency**.
2. **`kev-27b` fits 16 GB Cloud TPU v5e via `TP=8` KV-head replication + headless vocab sharding (`flide-torchtpu 0.3.0`):** Achieves **`99.0%` S1MB accuracy** (`brier=0.01487`, `0.00%` confident error rate at `p >= 0.9`, matching A100-40GB and L4) and **`18.72×`** APC-busted cold state-forking speedup on W3 (`98.8%` of theoretical).
3. **Gen-5 TPU v5e Mosaic tile ablation (`T=2048`):** `256×512` outperformed `128×256` by **2.06×** on `groups=4` (`0.203 ms` vs `0.419 ms`, `max_diff=0.00211`) and **+4%** on `groups=3` (`0.192 ms` vs `0.200 ms`, `max_diff=0.00215`); native Pallas GDN v3 passed `n_kq=2, n_v=6` (`max_diff=0.00002`).
4. **Cross-engine `vllm-torchtpu` on TPU v5e, v6e & v7x:** See [`../v0.3-all-platforms/README.md`](../v0.3-all-platforms/README.md) (includes the unmerged `vllm-torchtpu` fork-prefill patch results with full disclosures).
