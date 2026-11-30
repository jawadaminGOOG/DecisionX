# Add experimental DecisionX benchmark track for System-One decision models / 添加面向 System-One 决策模型的实验性 DecisionX 基准测试轨道

## Summary

Adds an opt-in, experimental `DecisionX` benchmark track under `experimental/decisionx/` for native System-One decision models (`jaredpalmer/kev-27b` and `OmniJev/OneJev1.6-4B`, plus an experimental cross-engine `Qwen/Qwen3.5-27B` comparison over `/v1/systemone`; a `/v1/decisions` adapter is also included in the CLI). Generative decode benchmarks (`tok/s/user`) do not apply to zero-decode decision models that fork shared context across parallel questions. DecisionX standardizes empirical non-dominated Pareto frontiers (**p95 time to decision** vs. **decisions/sec/physical chip**), same-precision branch-isolation exactness (`max TVD < 0.02`, `mean TVD < 0.005`, `0` confident top-1 flips), state-forking speedup, and companion `S1MB` calibration across GPUs and TPUs.

- **Specification & Reference Results:** [jawadaminGOOG/DecisionX](https://github.com/jawadaminGOOG/DecisionX) ([RFC-001](https://github.com/jawadaminGOOG/DecisionX/blob/main/docs/RFC-001-decisionx.md), [summary.csv](https://github.com/jawadaminGOOG/DecisionX/blob/main/results/v0.1-reference/summary.csv), [CALIBRATION.md](https://github.com/jawadaminGOOG/DecisionX/blob/main/results/v0.1-reference/CALIBRATION.md))
- **End-to-End Multi-Hardware Reference (`228` live operating points across NVIDIA B200 and Cloud TPU v7x):**[^1]
  - `jaredpalmer/kev-27b` (BF16): `99.0%` `S1MB (n=100)` accuracy on both NVIDIA B200 (`flide 0.1.22`, Brier `0.0230`, `W1=86.9 / W2=70.2 / W3=24.2` d/s/c) and Cloud TPU v7x (`flide-torchtpu 0.1.0`, Brier `0.0231`, `W1=50.1 / W2=50.6 / W3=20.4` d/s/c).
  - `OmniJev/OneJev1.6-4B` (BF16): `91.0%` `S1MB (n=100)` accuracy on both NVIDIA B200 (`flide 0.1.22`, Brier `0.1179`, `W1=399.7 / W2=314.5 / W3=103.2` d/s/c) and Cloud TPU v7x (`flide-torchtpu 0.1.0`, Brier `0.1172`, `W1=165.2 / W2=173.4 / W3=89.6` d/s/c).
  - `Qwen/Qwen3.5-27B` (BF16, experimental `/v1/systemone` 2×2 check):[^2] On NVIDIA B200, `Flide 0.1.22` runs at `1.67x` (W1), `3.11x` (W2), and `1.56x` (W3) over `vLLM 0.34.0` (APC ON). On Cloud TPU v7x, `flide-torchtpu 0.1.0` runs at `2.15x` (W1), `4.28x` (W2), and `5.60x` (W3) over `vllm-torchtpu 0.33.0` (APC ON, with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922)).

[^1]: Reference peaks are closed-loop (`c >= DP` for Pareto; open-loop sweeps are in `summary.csv`). Collected with `trials=1`, `32–128` requests/point, `builtin-public-prose` (12 synthetic paragraphs, exact model tokenization), first-point warmup per workload (updated to per-level warmup for v0.2), and `builtin-triage-10` sweep smoke calibration (full `S1MB n=100` via `decisionx verify`). TPU runs used `flide-tpu serve-dist`.
[^2]: Experimental cross-engine check: all four `Qwen/Qwen3.5-27B` `/v1/systemone` stacks had bundled-vs-isolated `max TVD` in `0.023–0.061` (above the `0.02` Gate 1 threshold) with `100%` `builtin-triage-10` smoke accuracy. Layout and sweep ranges differed across engines (`vllm-torchtpu` ran `TP=2 DP=4` vs. `flide-torchtpu` `TP=1 DP=8`; B200 `vLLM` was swept to `c=16` vs. `c=32` on Flide).

<details>
<summary>Validation details</summary>

- **Published results artifacts:** [results/v0.1-reference/README.md](https://github.com/jawadaminGOOG/DecisionX/blob/main/results/v0.1-reference/README.md), [summary.csv](https://github.com/jawadaminGOOG/DecisionX/blob/main/results/v0.1-reference/summary.csv), [CALIBRATION.md](https://github.com/jawadaminGOOG/DecisionX/blob/main/results/v0.1-reference/CALIBRATION.md).
- **Live NVIDIA B200 runs (`flide 0.1.22` + `vllm 0.34.0`):**
  - `OmniJev/OneJev1.6-4B` BF16 (`TP=1`): `max_tvd=0.00850` (`mean=0.00124`), `S1MB (n=100)` `91.0%` / `0.1179` Brier, `0` failed requests.
  - `jaredpalmer/kev-27b` BF16 (`TP=1/2/4`): `max_tvd=0.01122 / 0.00895 / 0.01278`, `S1MB (n=100)` `99.0%` / `0.0230` Brier, `0` failed requests.
  - `Qwen/Qwen3.5-27B` BF16 (`TP=1`, experimental): `vllm 0.34.0` (`W1=48.5 / W2=20.8 / W3=14.8` d/s/c, `max_tvd=0.03796`) vs. `flide 0.1.22` (`W1=80.7 / W2=64.8 / W3=23.0` d/s/c, `max_tvd=0.02347`).
- **Live Cloud TPU v7x runs (`flide-torchtpu 0.1.0` + `vllm-torchtpu 0.33.0`):**
  - `OmniJev/OneJev1.6-4B` BF16 (`TP=1 DP=8` = `2xDP/chip`, `TP=2`): `max_tvd=0.00629 / 0.00792`, `S1MB (n=100)` `91.0%` / `0.1172` Brier, W3 state-forking `16.27x`.
  - `jaredpalmer/kev-27b` BF16 (`TP=1 DP=8`, `TP=2`, `TP=4`): `max_tvd=0.00771 / 0.00957 / 0.01244`, `S1MB (n=100)` `99.0%` / `0.0231` Brier, W3 state-forking `18.10x`.
  - `Qwen/Qwen3.5-27B` BF16 (experimental): `flide-torchtpu` (`TP=1 DP=8`) `W1=42.4 / W2=38.7 / W3=20.3` d/s/c (`17.99x` W3 state-forking) vs. `vllm-torchtpu 0.33.0` (`TP=2 DP=4`, APC ON, with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922)) `W1=19.7 / W2=9.05 / W3=3.62` d/s/c (`1.90x` bench-embedded W3 forking, `0` failed requests across all 18 points).

</details>

<details>
<summary>AI model disclosure</summary>

- Model/version: Gemini-family coding model (exact model version identifier not exposed by the host runtime and could not be verified)
- Role: Assisted with DecisionX CLI implementation, chart plotting, wrapper scripts, and documentation; all live GPU/TPU cluster runs and result checks were executed against real hardware.

</details>

<details>
<summary>PR checklist and change type</summary>

## Type of Change

- [ ] Bug fix
- [x] New feature
- [ ] Configuration change
- [ ] Documentation update
- [ ] Other (please describe)

## Checklist

- [x] I have completed the AI model disclosure and kept it current
- [x] I have tested my changes locally
- [x] I have updated documentation if necessary
- [x] **If `python -m infx.matrix.changed --base origin/main` lists affected config keys, I have appended one new entry covering them to the physical end of `inferencex-e2e/perf-changelog.yaml`; if it lists none, I have added none. I have not edited historical entries** *(N/A — experimental track only, no matrix configs touched)*
- [ ] **If this PR appends an `inferencex-e2e/perf-changelog.yaml` entry, it carries exactly one primary sweep label** (a maintainer applies it on fork PRs): `full-sweep-fail-fast` (recommended), `full-sweep-enabled`, or `non-canary-full-sweep-enabled`. Optional modifiers `all-evals`, `evals-only`, `agentx-fast`, and `evals-last` require a primary label; `evals-only` and `agentx-fast` block reuse while applied. *(N/A — no `perf-changelog.yaml` entry)*
- [ ] **Before merging via reuse, a maintainer with write access to the repository has commented `/use <run_id>` (or the legacy `/reuse-sweep-run`) on this PR**. Do this **only once there is a final full sweep that is all green with evals passing**, since after this comment the primary sweep label will no longer automatically kick off new sweeps. Remove and re-add the primary sweep label to force a new sweep. *(N/A — experimental track only)*

</details>

<details>
<summary>中文</summary>

本 PR 在 `experimental/decisionx/` 下新增面向原生 System-One 决策模型（如 `jaredpalmer/kev-27b`、`OmniJev/OneJev1.6-4B`，以及通过 `/v1/systemone` 进行的实验性 `Qwen/Qwen3.5-27B` 跨引擎对比）的实验性 `DecisionX` 基准测试轨道。由于 System-One 决策模型零自回归解码，传统 `tok/s/user` 指标不适用。DecisionX 通过实证非支配 Pareto 前沿（**p95 决策延迟** vs **每物理芯片每秒决策数**）、同精度分支隔离门控（`max TVD < 0.02`、`mean TVD < 0.005`、零 top-1 翻转）、状态分叉加速比及公开 `S1MB` 校准表，实现跨 GPU 与 TPU 的对比。

- **改动类型：** 新功能（实验性轨道，不修改现有 InferenceX 矩阵配置或 `perf-changelog.yaml`）。
- **AI 模型使用说明：** 使用 Gemini 系列编码模型辅助编写 CLI、绘图脚本与文档（运行环境未暴露精确模型版本号，无法核实具体版本标识）；所有 GPU/TPU 实测均在真实硬件上运行验证。
- **端到端实测参考（228 个 NVIDIA B200 与 Cloud TPU v7x 实测点，详见 [summary.csv](https://github.com/jawadaminGOOG/DecisionX/blob/main/results/v0.1-reference/summary.csv) 与 [CALIBRATION.md](https://github.com/jawadaminGOOG/DecisionX/blob/main/results/v0.1-reference/CALIBRATION.md)）：**
  - `jaredpalmer/kev-27b`（BF16）：B200（`flide 0.1.22`）与 TPU v7x（`flide-torchtpu 0.1.0`）在 `S1MB (n=100)` 均达 `99.0%`（Brier `0.0230` vs `0.0231`），W3 吞吐分别为 `24.2` 与 `20.4` d/s/c。
  - `OmniJev/OneJev1.6-4B`（BF16）：两者 `S1MB (n=100)` 均为 `91.0%`（Brier `0.1179` vs `0.1172`），W3 吞吐分别为 `103.2` 与 `89.6` d/s/c。
  - `Qwen/Qwen3.5-27B`（BF16，实验性对比，四组实测 `max TVD` 位于 `0.023–0.061`）：B200 上 `Flide 0.1.22` 为 `vLLM 0.34.0`（APC 开启）的 `1.67x / 3.11x / 1.56x`；TPU v7x 上 `flide-torchtpu 0.1.0` 为 `vllm-torchtpu 0.33.0`（含 [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922)）的 `2.15x / 4.28x / 5.60x`（并行布局与并发上限详见英文脚注）。

</details>
