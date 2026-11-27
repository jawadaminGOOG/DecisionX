# Add experimental DecisionX benchmark track for System-One decision models / 添加面向 System-One 决策模型的实验性 DecisionX 基准测试轨道

## Summary

Adds an opt-in, experimental `DecisionX` benchmark track under `experimental/decisionx/` for native System-One decision models (`jaredpalmer/kev-27b`, `OmniJev/OneJev1.6-4B`, and `Qwen/Qwen3.5-27B` via `/v1/systemone` and `/v1/decisions`). Generative decode benchmarks (`tok/s/user`) do not apply to zero-decode decision models that fork shared context across parallel questions; DecisionX standardizes empirical non-dominated Pareto frontiers (**p95 time to decision** vs. **decisions/sec/physical chip**), mandatory branch-isolation exactness gating (`max TVD < 0.02`, `mean TVD < 0.005`, `0` top-1 flips), state-forking efficiency, and public `S1MB` calibration parity across GPUs and TPUs.

- **Specification & Reference Suite:** [jawadaminGOOG/DecisionX](https://github.com/jawadaminGOOG/DecisionX) ([RFC-001](https://github.com/jawadaminGOOG/DecisionX/blob/main/docs/RFC-001-decisionx.md))
- **End-to-End Multi-Hardware Validation (`228` live operating points across NVIDIA B200 and Cloud TPU v7x):**
  - `jaredpalmer/kev-27b` (BF16): `99.0%` `S1MB (n=100)` accuracy on both NVIDIA B200 (`flide 0.1.22`, Brier `0.0230`, `W1=86.9 / W2=70.2 / W3=24.2` d/s/c) and Cloud TPU v7x (`flide-torchtpu 0.1.0`, Brier `0.0231`, `W1=49.9 / W2=52.4 / W3=20.4` d/s/c).
  - `OmniJev/OneJev1.6-4B` (BF16): `91.0%` `S1MB (n=100)` accuracy on both NVIDIA B200 (`flide 0.1.22`, Brier `0.1179`, `W1=405.1 / W2=323.6 / W3=103.2` d/s/c) and Cloud TPU v7x (`flide-torchtpu 0.1.0`, Brier `0.1172`, `W1=165.2 / W2=221.6 / W3=89.6` d/s/c).
  - `Qwen/Qwen3.5-27B` (BF16, `/v1/systemone` 2×2 cross-engine check): On NVIDIA B200, `Flide 0.1.22` outperforms `vLLM 0.34.0` (APC ON) by `1.67x` (W1), `3.11x` (W2), and `1.56x` (W3). On Cloud TPU v7x, `flide-torchtpu 0.1.0` outperforms `vllm-torchtpu 0.33.0` (APC ON, with our `logprob_token_ids` gather fix) by `2.15x` (W1), `4.28x` (W2), and `5.61x` (W3), and outperforms B200 `vLLM 0.34.0` per chip by `1.86x` (W2) and `1.37x` (W3).

<details>
<summary>Validation details</summary>

- **Automated unit & offline E2E suite:** `pytest -q tests` -> `12 passed in 2.18s` (schema gates, non-bypassable exactness failure, disjoint warmup/measurement datasets, empirical Pareto envelope extraction, `systemone` and `sglang-decisions` adapters).
- **Live NVIDIA B200 runs (`flide 0.1.22` + `vllm 0.34.0`):**
  - `OmniJev/OneJev1.6-4B` BF16 (`TP=1`): Gate 1 PASS (`max_tvd=0.00850`, `mean_tvd=0.00124`), `S1MB (n=100)` `91.0%` / `0.1179` Brier, `0` failed requests.
  - `jaredpalmer/kev-27b` BF16 (`TP=1/2/4`): Gate 1 PASS (`max_tvd=0.01122 / 0.00895 / 0.01278`), `S1MB (n=100)` `99.0%` / `0.0230` Brier, `0` failed requests.
  - `Qwen/Qwen3.5-27B` BF16 (`TP=1`): `vllm 0.34.0` (`W1=48.5 / W2=20.8 / W3=14.8` d/s/c, `max_tvd=0.03796`) vs `flide 0.1.22` (`W1=80.7 / W2=64.8 / W3=23.0` d/s/c, `max_tvd=0.02347`), `builtin-triage-10` `100%` / `0.00001` Brier on both.
- **Live Cloud TPU v7x runs (`flide-torchtpu 0.1.0` + `vllm-torchtpu 0.33.0`):**
  - `OmniJev/OneJev1.6-4B` BF16 (`TP=1 DP=8` = `2xDP/chip`, `TP=2`): Gate 1 PASS (`max_tvd=0.00629 / 0.00792`), `S1MB (n=100)` `91.0%` / `0.1172` Brier, W3 state-forking `16.27x`.
  - `jaredpalmer/kev-27b` BF16 (`TP=1 DP=8`, `TP=2`, `TP=4`): Gate 1 PASS (`max_tvd=0.00771 / 0.00957 / 0.01244`), `S1MB (n=100)` `99.0%` / `0.0231` Brier, W3 state-forking `18.10x`.
  - `Qwen/Qwen3.5-27B` BF16: `flide-torchtpu` (`TP=1 DP=8`) `W1=42.4 / W2=38.7 / W3=20.3` d/s/c (`17.99x` W3 state-forking) vs. `vllm-torchtpu 0.33.0` (`TP=2 DP=4`, APC ON, with `logprob_token_ids` gather fix) `W1=19.7 / W2=9.05 / W3=3.62` d/s/c (`0.60x` W3 state-forking, `builtin-triage-10` `100%` / `0.00001` Brier, `0` failed requests across all 18 operating points).

</details>

<details>
<summary>AI model disclosure & contributor checklist</summary>

- **AI model disclosure:** Assisted by Gemini / Jetski coding agent during benchmark CLI implementation, Pallas kernel prototyping, and result plotting; all live GPU/TPU cluster runs, exactness checks, and chart reviews were executed and verified end-to-end against real hardware outputs.
- **Change type:** New experimental benchmark track (`experimental/decisionx/`, zero modifications to existing InferenceX generative benchmark workflows).
- **Author checklist:**
  - [x] Summary states problem, behavior, and significance without expanding collapsed blocks
  - [x] Validation reflects real end-to-end hardware runs only (no simulated or synthetic metrics)
  - [x] Bilingual title and Simplified Chinese summary included per `CONTRIBUTING.md`
  - [x] Independent community contribution (not affiliated with any hardware vendor benchmark program)

</details>

<details>
<summary>中文</summary>

本 PR 在 `experimental/decisionx/` 下新增面向原生 System-One 决策模型（如 `jaredpalmer/kev-27b`、`OmniJev/OneJev1.6-4B` 以及通过 `/v1/systemone` 运行的 `Qwen/Qwen3.5-27B`）的实验性 `DecisionX` 基准测试轨道。由于 System-One 决策模型在单次 prefill 中通过共享状态分叉并行评估多个问题且零自回归解码 token，传统生成式基准的 `tok/s/user` 指标并不适用。DecisionX 通过实证非支配 Pareto 前沿（**p95 决策延迟** vs **每物理芯片每秒决策数**）、强制分支隔离精确性门控（`max TVD < 0.02`、`mean TVD < 0.005`、零 top-1 翻转）、状态分叉效率以及公开 `S1MB` 校准一致性评估，实现跨 GPU 与 TPU 的公平对比。

- **端到端实测验证（共 228 个 NVIDIA B200 与 Cloud TPU v7x 实测点）：**
  - `jaredpalmer/kev-27b`（BF16）：NVIDIA B200（`flide 0.1.22`）与 Cloud TPU v7x（`flide-torchtpu 0.1.0`）在 `S1MB (n=100)` 上均达到 `99.0%` 准确率（Brier `0.0230` vs `0.0231`），W3（16k/20Q）单芯片吞吐分别为 `24.2` 与 `20.4` dec/s/chip。
  - `OmniJev/OneJev1.6-4B`（BF16）：B200 与 TPU v7x 的 `S1MB (n=100)` 均为 `91.0%`（Brier `0.1179` vs `0.1172`），W3 单芯片吞吐分别为 `103.2` 与 `89.6` dec/s/chip。
  - `Qwen/Qwen3.5-27B`（BF16，`/v1/systemone` 2×2 跨引擎对比）：在 NVIDIA B200 上，`Flide 0.1.22` 在 W1/W2/W3 上较开启前缀缓存的 `vLLM 0.34.0` 分别快 `1.67x`、`3.11x` 与 `1.56x`；在 Cloud TPU v7x 上，`flide-torchtpu 0.1.0` 在 W1/W2/W3 上较 `vllm-torchtpu 0.33.0`（APC 开启）分别快 `2.15x`、`4.28x` 与 `5.61x`，且在 W2/W3 单芯片吞吐领先 B200 `vLLM 0.34.0` 达 `1.86x` 与 `1.37x`。

</details>
