# DecisionX v0.3 Cross-Generation & Cross-Engine Summary — TPU v5e / v6e / v7x (`Flide` & `vllm-torchtpu`) vs. NVIDIA L4 / A100 / G4 / H100 / B200

> **IMPORTANT CAVEAT — Unmerged `vllm-torchtpu` Fork-Prefill Patch (`0.34.0-fork-stageB`):**
> All `vllm-torchtpu` **`0.34.0-fork-stageB`** results in this directory were benchmarked against an **in-development, unmerged patch** implementing block-sparse fork attention (`tpu_fork_prefill=true`) and two-pass fork-safe GDN on top of `vllm-torchtpu` nightly (plus single-host `TP=1` slice binding for TPU v7x `TP=1 DP=2`). These patches are **not yet upstreamed** into `vllm-project/vllm-torchtpu`.
> - **`0.34.0-config-stageA`** represents the upstream `vllm-torchtpu` nightly baseline with serving-config tuning only (`--enable-prefix-caching`, `--max-num-batched-tokens 20480`, `TPU_GDN_PREFILL_CHECKPOINT=1`).
> - **`Qwen/Qwen3.5-27B`** runs are marked **`experimental`** (base model `max_tvd > 0.02`, `builtin-triage-10` smoke calibration). On TPU v5e `OneJev1.6-4B`, `vllm-torchtpu` Stage B passed Gate 1 (`max_tvd=0.0115`) and `S1MB (n=100)` but is tagged `experimental` because `--tokenizer` was omitted in that run; on TPU v6e `OneJev1.6-4B` (`--tokenizer` passed), both Stage A and Stage B achieved full **`certified`** tier.
> - For strictly certified, published-release-only results, see [`../v0.2-wave3-v6e/README.md`](../v0.2-wave3-v6e/README.md) (`flide-torchtpu 0.2.0` + `flide 0.2.3`) and [`../v0.3-wave4-v5e/README.md`](../v0.3-wave4-v5e/README.md) (`flide-torchtpu 0.3.0` + `flide 0.2.3`).

---

## 1. Cross-Engine Comparison — `Qwen/Qwen3.5-27B` (BF16, Experimental)

Includes **Cloud TPU v5e, v6e, and v7x** (`vllm-torchtpu` Stage A baseline vs. unmerged Stage B fork-prefill patch, plus `flide-torchtpu`) alongside **NVIDIA B200** (`Flide` & `vLLM`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_dark.png">
  <img alt="DecisionX Cross-Engine — Qwen/Qwen3.5-27B (BF16)" src="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto — Qwen/Qwen3.5-27B (BF16)" src="./charts/decisionx_Qwen_Qwen3_5-27B_bf16_pareto_light.png" width="100%">
</picture>

## 2. All-Accelerator Comparison — `OmniJev/OneJev1.6-4B` (BF16)

Includes all **8 accelerators** (**TPU v5e, v6e, v7x** + **NVIDIA L4, A100-40GB, RTX PRO 6000, H100, B200**) and both **`flide-torchtpu`** and **`vllm-torchtpu`** (Stage A & unmerged Stage B patch on v5e and v6e).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_dark.png">
  <img alt="DecisionX All-Platform — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_light.png" width="100%">
</picture>

## 3. All-Accelerator Comparison — `jaredpalmer/kev-27b` (BF16, Certified)

Includes all **8 accelerators** (**TPU v5e, v6e, v7x** via `flide-torchtpu` + **NVIDIA L4, A100-40GB, RTX PRO 6000, H100, B200** via `Flide`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_dark.png">
  <img alt="DecisionX All-Platform — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_light.png" width="100%">
</picture>

---

## 4. `vllm-torchtpu` Unmerged Fork-Prefill Patch vs. Baseline Across All 3 TPU Generations

All `Stage B` numbers below are **3-trial medians** on `HuggingFaceFW/fineweb-edu:sample-10BT` (`19/19` live kernel tests passed on **v5e, v6e, and v7x**).

| TPU Gen | Model (BF16) | Arm (Patch Status) | Layout | Tier | W1 Peak (`p50@low-c`) | W2 Peak (`p50@low-c`) | W3 Peak (`p50@low-c`) | Stage B vs. Stage A (W1 / W2 / W3) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **TPU v5e** | `OneJev1.6-4B` | Stage A (upstream config) | `TP=4 DP=1` | `experimental` | `10.91` (`163 ms`) | `11.13` (`432 ms`) | `4.60` (`1.56 s`) | — |
| **TPU v5e** | `OneJev1.6-4B` | **Stage B (unmerged patch)** | `TP=4 DP=1` | `experimental`[^v5etok] | **`21.29`** (`90 ms`) | **`19.49`** (`371 ms`) | **`6.49`** (`1.37 s`) | **`+95%` / `+75%` / `+41%`** |
| **TPU v5e** | `Qwen3.5-27B` | **Stage B (unmerged patch)**[^v5e27a] | `TP=8 DP=1` | `experimental` | **`3.54`** (`194 ms`) | **`2.97`** (`801 ms`) | **`1.46`** (`2.41 s`) | `4.02× / 7.28× / 11.02×` cold fork |
| **TPU v6e** | `OneJev1.6-4B` | Stage A (upstream config) | `TP=4 DP=1` | `certified` | `20.81` (`97 ms`) | `24.32` (`286 ms`) | `6.68` (`801 ms`) | — |
| **TPU v6e** | `OneJev1.6-4B` | **Stage B (unmerged patch)** | `TP=4 DP=1` | **`certified`** | **`34.38`** (`60 ms`) | **`34.73`** (`221 ms`) | **`9.58`** (`857 ms`) | **`+65%` / `+43%` / `+43%`** |
| **TPU v6e** | `Qwen3.5-27B` | Stage A (upstream config) | `TP=4 DP=1` | `experimental` | `7.33` (`194 ms`) | `8.06` (`656 ms`) | `2.95` (`2.49 s`) | — |
| **TPU v6e** | `Qwen3.5-27B` | **Stage B (unmerged patch)** | `TP=4 DP=1` | `experimental` | **`11.48`** (`130 ms`) | **`10.73`** (`486 ms`) | **`5.02`** (`1.56 s`) | **`+57%` / `+33%` / `+70%`** |
| **TPU v7x** | `Qwen3.5-27B` | Stage A (upstream config) | `TP=2 DP=1` | `experimental` | `29.48` (`215 ms`) | `19.98` (`687 ms`) | `12.93` (`1.89 s`) | — |
| **TPU v7x** | `Qwen3.5-27B` | **Stage B (unmerged patch)** | `TP=2 DP=1` | `experimental` | **`42.37`** (`160 ms`) | **`36.36`** (`528 ms`) | **`17.76`** (`1.59 s`) | **`+44%` / `+82%` / `+37%`** |
| **TPU v7x** | `Qwen3.5-27B` | **Stage B (unmerged patch)** | `TP=1 DP=2` | `experimental` | **`47.99`** (`313 ms`) | **`39.83`** (`890 ms`) | **`19.39`** (`2.51 s`) | **`+63%` / `+99%` / `+50%`** (vs Stage A `TP=2`) |

[^v5etok]: Passed Gate 1 (`max_tvd=0.0115`) and `S1MB (n=100)`; tagged `experimental` only because `--tokenizer` was omitted on the v5e `vllm-torchtpu` invocation.
[^v5e27a]: Upstream Stage A (`--enable-prefix-caching` + `TPU_GDN_PREFILL_CHECKPOINT=1`) on `Qwen/Qwen3.5-27B TP=8` (`block_size=400`) returned `max_tvd=0.623` on W1 and HTTP 400 on W2, whereas Stage B (`tpu_fork_prefill=true`, `--num-gpu-blocks-override 80`) completed W1/W2/W3 cleanly (`builtin-triage-10` accuracy `100%`) at `96%` of dedicated `flide-torchtpu 0.3.0` W3 throughput (`1.46` vs `1.52 d/s/c`).

See [CALIBRATION.md](./CALIBRATION.md) and [summary.csv](./summary.csv) (`1,188` trial points across all 8 accelerators and `20` charts in [`./charts/`](./charts/)).
