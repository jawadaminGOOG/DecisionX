# DecisionX

> **Disclaimer:** DecisionX is an independent, vendor-neutral open-source benchmark proposal and toolset, and is not affiliated with any formal vendor benchmark program.

**DecisionX** is an open, hardware- and engine-neutral systems and Pareto benchmark standard for native **System-One decision models**—built to compare accelerators (NVIDIA GPUs, AMD GPUs, Google Cloud TPUs) and serving engines (`Flide`, `SGLang`, `vLLM`, `TorchTPU`) apples to apples across latency and throughput regimes.

Read the complete design specification in [**docs/RFC-001-decisionx.md**](docs/RFC-001-decisionx.md).

---

## Why DecisionX Exists

### System-One Decision Models
Alongside generative language models that write text token by token, many production software workflows—guardrails, ticket and alert routing, multi-rule policy auditing, and agent control loops—rely on **System-One decision models** (such as `jaredpalmer/kev-27b` and `OmniJev/OneJev1.6-4B`). Given a **shared context** and a **bundle of typed questions** (binary checks, multiple-choice routing, ordinal scores), these models execute a single prefill forward pass with **zero autoregressive decode steps** and return calibrated probabilities for every question.

Modern serving engines accelerate these calls with **exact state forking**: encoding the shared context once into attention KV cache (and, for hybrid architectures, recurrent linear-attention state), then branching every question in parallel with isolated masks so no question can leak attention into another.

### The Gap Between Existing Benchmarks
- **Generative serving suites (e.g., InferenceX):** Measure output throughput against decode interactivity (`tok/s/user`). Because decision models emit zero generated tokens, the decode-speed axis is undefined, single-config concurrency sweeps flatten into a vertical wall once saturated, and single-prompt traffic misses multi-question state forking.
- **Decision capability leaderboards (e.g., S1MB, JevBench, SO-Arena):** Measure task accuracy and calibration, not accelerator throughput per physical chip under steady-state load.

### What an Infrastructure Engineer Gets Out of DecisionX
1. **Fair cross-hardware selection:** Sweeping each accelerator's valid parallelism layouts (`TP`, `DP`) and load levels (`c` or Poisson arrival rate `λ`) and plotting the **empirical non-dominated Pareto envelope** reveals which chip and serving engine actually wins at any target latency—capturing both static replicas and continuous-batching engines fairly.
2. **Actionable deployment recipe & fleet sizing:** Every point on the frontier corresponds to a concrete, verified `(TP, DP, Precision, Load)` configuration, giving teams both the exact serving flags and the per-chip capacity needed to size production clusters.
3. **Engine & compiler scoreboard:** Tracks whether new kernels, linear-attention solvers, continuous batchers, or quantization paths genuinely expand a chip's frontier—and quantifies **State-Forking Efficiency** (measured speedup vs. theoretical token-work reduction)—without degrading calibrated probabilities.

---

## Version 1 Standard (At a Glance)

### Model Roster (Native System-One Only)
- **Large Frontier Tier (27B Hybrid GDN + Attention):** `jaredpalmer/kev-27b`
- **Compact Low-Latency Tier (4B):** `OmniJev/OneJev1.6-4B`

### Canonical Stateless Workloads (`0%` Cross-Request Reuse)
Like InferenceX, DecisionX reports factual latency and throughput curves without prescribing arbitrary SLAs:

| ID | Archetype | Shared Context | Questions / Bundle | Question Mix |
| :--- | :--- | :---: | :---: | :--- |
| **`W1`** | **Inline Triage** | `1,024` tokens | `5` | 3 binary (`noul`), 2 four-way `choice` |
| **`W2`** | **Multi-Rule Policy Audit** | `4,096` tokens | `15` | 8 binary, 5 `choice`, 2 ordinal `score` |
| **`W3`** | **Long-Document Evaluation** | `16,384` tokens | `20` | 10 binary, 6 `choice`, 4 ordinal `score` |

- **Performance payloads:** Deterministically sliced to exact token lengths with zero cross-request prefix reuse; supports Hugging Face corpora (`fineweb` / `wikipedia`) as well as `builtin-public-prose` (12 synthetic prose paragraphs used in the v0.1 reference runs).
- **Accuracy & calibration validation:** Never evaluated on performance prompts—validated on public labeled suites (`hotchpotch/S1MB-english-v1`, Kev's public evaluation suite) plus a built-in 10-case triage smoke check.

### Primary Axes & Mandatory Certification Gates
- **Pareto Axes:** **p95 time to decision (ms, lower is better)** vs. **Decisions / sec / physical chip (higher is better)**, separated cleanly by precision (`BF16` vs. `FP8`) and engine version.
- **Serving Modes:** Supports both **Online (open-loop Poisson arrivals, `--arrival-rates`)** and **Offline / Saturation (closed-loop `--conc-list` with `--min-duration-sec` and `--trials`)**, using strictly disjoint seeds for warmup and every measured point to eliminate unintentional prefix-cache reuse.
- **Reliability & Wire Validity:** `0` failed, timed-out, non-finite, unnormalized, or key-mismatched responses across every operating point.
- **Gate 1 — Non-Bypassable Branch-Isolation Exactness & State-Forking Efficiency:** Across all DP replicas, bundled multi-question probabilities must match unsalted isolated single-question evaluation at the same precision (**`max TVD < 0.02`**, **`mean TVD < 0.005`**, **`0` confident top-1 flips**, **`0` correlated-key stress errors**). Missing exactness (`--skip-verify`) keeps runs out of default verified plots. Also reports measured **State-Forking Efficiency** and a separate timing-only APC-busted **`ColdProbe`** (in-place header salt, probabilities discarded so Gate 1 TVD stays unsalted) vs. theoretical token-work reduction.
- **Gate 2 — Companion Calibration & Trusted BF16 Reference Check:** Publishes `Accuracy`, symmetric `[0, 1]` `Brier Score` (`0.5 * sum_k (p_k - y_k)^2`, logged as `brier_formula="symmetric_0_1"`), `ECE`, `NLL`, and `Confident Error Rate @ p >= 0.9` on labeled public suites (`hotchpotch/S1MB-english-v1`). In `decisionx/v0.2`, `certified` status requires exact tokenization plus full `S1MB (n>=100)` calibration; optional `--reference-calibration` and `--reference-url` flags gate against a trusted BF16 baseline.

---

## Reference Results

- **`v0.3` All-Platform & Cross-Engine Summary (TPU v5e / v6e / v7x + NVIDIA L4 / A100-40GB / RTX PRO 6000 / H100 / B200):** `1,188` operating points (`20` charts) spanning all 8 accelerators across `Flide`, [`flide-torchtpu 0.3.0`](https://pypi.org/project/flide-torchtpu/0.3.0/), and `vllm-torchtpu` across all 3 TPU generations — see [`results/v0.3-all-platforms/README.md`](results/v0.3-all-platforms/README.md). *(Caveat: `vllm-torchtpu` `0.34.0-fork-stageB` results reflect an in-development, unmerged fork-prefill patch not yet upstreamed into `vllm-project/vllm-torchtpu`.)*
- **`v0.3` Cloud TPU v5e vs. NVIDIA L4 & A100-40GB (Certified BF16, `flide 0.2.3` + `flide-torchtpu 0.3.0`):** `282` certified 3-trial closed-loop operating points with independent Gate 1 + `S1MB (n=100)` verification (`TPU v5e` #1 on `dec/$` for `OneJev1.6-4B` W2/W3 and `kev-27b` W3, beating 4× L4 by `2.07× dec/$` and `6.05×` lower W3 latency) — see [`results/v0.3-wave4-v5e/README.md`](results/v0.3-wave4-v5e/README.md).
- **`v0.2` Multi-Hardware Showdown (Cloud TPU v6e vs. NVIDIA H100 & RTX PRO 6000, `flide 0.2.3`):** `396` 3-trial closed-loop operating points on `HuggingFaceFW/fineweb-edu:sample-10BT` with `S1MB (n=100)` symmetric `[0, 1]` Brier parity and `ColdProbe` state-forking efficiency — see [`results/v0.2-wave3-v6e/README.md`](results/v0.2-wave3-v6e/README.md).
- **`v0.1` Reference Results (Cloud TPU v7x vs. NVIDIA B200, `Flide` vs. `vLLM`):** `228` harvested operating points across `OmniJev/Flide 0.1.22` and `vLLM 0.34.0` on NVIDIA B200, and [`flide-torchtpu 0.1.0`](https://github.com/jawadaminGOOG/flide-torchtpu) and `vllm-torchtpu 0.33.0` on Cloud TPU v7x — see [`results/v0.1-reference/README.md`](results/v0.1-reference/README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./results/v0.3-all-platforms/charts/decisionx_jaredpalmer_kev-27b_bf16_dark.png">
  <img alt="DecisionX All-Platform — jaredpalmer/kev-27b (BF16)" src="./results/v0.3-all-platforms/charts/decisionx_jaredpalmer_kev-27b_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./results/v0.3-all-platforms/charts/decisionx_OmniJev_OneJev1_6-4B_bf16_dark.png">
  <img alt="DecisionX All-Platform — OmniJev/OneJev1.6-4B (BF16)" src="./results/v0.3-all-platforms/charts/decisionx_OmniJev_OneJev1_6-4B_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./results/v0.3-all-platforms/charts/decisionx_Qwen_Qwen3_5-27B_bf16_dark.png">
  <img alt="DecisionX Cross-Engine — Qwen/Qwen3.5-27B (BF16): Flide vs. vLLM & vllm-torchtpu (unmerged fork-prefill patch)" src="./results/v0.3-all-platforms/charts/decisionx_Qwen_Qwen3_5-27B_bf16_light.png" width="100%">
</picture>

- **Cross-silicon `S1MB` (`n=100`) calibration parity:** `jaredpalmer/kev-27b` (BF16) scores **`99.0%` accuracy / `0.0231` Brier** on Cloud TPU v7x (`flide-torchtpu`) vs. **`99.0%` accuracy / `0.0230` Brier** on NVIDIA B200 (`flide 0.1.22`); `OmniJev/OneJev1.6-4B` (BF16) scores **`91.0%` / `0.1172` Brier** on TPU v7x vs. **`91.0%` / `0.1179` Brier** on B200 — all within Gate 1 (`max TVD = 0.0063–0.0128`) on both accelerators.[^1]
- **Long-context W3 (16k/20Q) parity & state-forking speedup:** Cloud TPU v7x (`flide-torchtpu`) reaches **`84–87%` of NVIDIA B200 per-chip throughput on W3** (`20.4` vs `24.2` dec/s/chip on `kev-27b`; `89.6` vs `103.2` on `OneJev1.6-4B`), achieving **`16.3x–18.1x`** measured state-forking speedup over isolated `Q=1` evaluation.
- **2×2 `Flide` vs. `vLLM` cross-engine comparison (`Qwen/Qwen3.5-27B`, `/v1/systemone`, APC ON):**[^2] On NVIDIA B200, `Flide 0.1.22` runs at **`1.67x`** (W1), **`3.11x`** (W2), and **`1.56x`** (W3) over `vLLM 0.34.0`. On Cloud TPU v7x, `flide-torchtpu 0.1.0` runs at **`2.15x`** (W1: `42.4` vs `19.7` d/s/c), **`4.28x`** (W2: `38.7` vs `9.05` d/s/c), and **`5.60x`** (W3: `20.3` vs `3.62` d/s/c) over `vllm-torchtpu 0.33.0` (`TP=2 DP=4`, with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922)) — and **`1.86x`** (W2) / **`1.37x`** (W3) over B200 `vLLM 0.34.0` per chip.
- **Gate 1 catches live FP8 drift identically across accelerators:** Dynamic per-token FP8 (`--quantize fp8`) exceeded the `0.02` Gate 1 threshold on both TPU v7x (`max TVD = 0.0277`) and B200 (`max TVD = 0.0321–0.0401`) and stays excluded from verified BF16 frontiers.

[^1]: Reference points used `trials=1`, `32–128` requests/point, and `builtin-public-prose` (12 synthetic paragraphs, exact model tokenization); TPU runs used `flide-tpu serve-dist`. See [results/v0.1-reference/README.md](results/v0.1-reference/README.md) for details.
[^2]: Experimental cross-engine track: all four `Qwen/Qwen3.5-27B` `/v1/systemone` stacks measured bundled-vs-isolated `max TVD` in `0.023–0.061` (above the `0.02` Gate 1 threshold) with `100%` `builtin-triage-10` smoke accuracy; layout/concurrency sweeps differed (`vllm-torchtpu` `TP=2 DP=4` vs. `flide-torchtpu` `TP=1 DP=8`; B200 `vLLM` swept to `c=16` vs. `c=32` on Flide).

## Quick Start

```bash
pip install -e ".[dev]"

# 1. Verify branch-isolation exactness (TVD < 0.02) and calibration
decisionx verify \
  --base-url http://127.0.0.1:8000 \
  --adapter systemone \
  --model jaredpalmer/kev-27b

# 2. Run W1/W2/W3 concurrency ladder sweep (supports `systemone` and `sglang-decisions`)
decisionx bench \
  --base-urls http://127.0.0.1:8000 \
  --adapter systemone \
  --accelerator nvidia-b200 \
  --physical-chips 1 \
  --engine flide \
  --model jaredpalmer/kev-27b \
  --precision bf16 \
  --tp 1 --dp 1 \
  --workloads W1,W2,W3 \
  --conc-list 1,2 \
  --out-dir ./results/b200_flide_tp1

# 3. Generate precision-separated Pareto charts, summary.csv, and CALIBRATION.md
decisionx plot --input-dir ./results --out-dir ./report
```

## Repository Layout

```text
DecisionX/
├── docs/RFC-001-decisionx.md          # Complete design specification (RFC)
├── decisionx/                         # Installable Python package & CLI
│   ├── adapters/                      # Wire adapters: /v1/systemone & /v1/decisions
│   ├── workloads.py                   # W1/W2/W3 definitions & public-corpus slicer
│   ├── verify.py                      # Same-precision TVD gate & calibration evaluator
│   ├── bench.py                       # Async concurrency ladder & JSON artifact writer
│   ├── plot.py                        # Precision-separated Pareto charts & CSV/MD tables
│   └── schema.py                      # Canonical Pydantic v2 schema (`decisionx/v0.2`, v0.1 compatible)
├── tests/                             # Unit & offline end-to-end tests (`pytest -v`)
└── inferencex_pr/experimental/decisionx/  # Thin integration track for InferenceX
```

## Planned for Version 2
- **Multi-turn incremental agent sessions** with standardized concurrent session counts and cache-memory rules.
- **Multimodal UI / screenshot triage** workloads for vision-capable System-One models.
- **Optional economic & power overlays** (`$/1M decisions` and `decisions/sec/kW`).
- **Expanded architectures & adapters** (MoE decision models, vLLM scoring endpoints).

## License

Apache-2.0 — see [LICENSE](LICENSE).
