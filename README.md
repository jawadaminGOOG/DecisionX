# DecisionX

> **Disclaimer:** DecisionX is an independent, vendor-neutral open-source benchmark standard and toolset, and is not affiliated with any formal vendor benchmark program.

**DecisionX** is an open, hardware- and engine-neutral systems benchmark for native **System-One decision models**. It gives infrastructure and serving-engine engineers an apples-to-apples way to compare accelerators (NVIDIA GPUs, AMD GPUs, and Google Cloud TPUs) and serving engines (Flide, SGLang, vLLM, and TorchTPU) across latency, throughput, and probability integrity.

For the complete design specification, read [**docs/RFC-001-decisionx.md**](docs/RFC-001-decisionx.md).

---

## What's New in `v0.4`

`v0.4` extends DecisionX beyond stateless text prompts (`W1–W3`) to evaluate **prefix-tree sharing, multi-turn agent caches, and multimodal screenshot reuse** under the same strict Gate 1 / Gate 2 integrity contract:

1. **Four New Workloads (`W4–W7`):**
   - **`W4-shared-rubric-burst`:** Concurrent requests sharing a long compliance rubric/system prompt across distinct documents, measuring cross-request prefix-tree amortization.
   - **`W5-agent-loop-edits`:** Multi-turn incremental agent trajectories with mid-trajectory branch edits, measuring Patricia prefix reuse, cache HBM footprint, and rollback correctness.
   - **`W6-multimodal-gui-agent`:** Deterministic offline PNG screenshots (`<image:1>..N`) covering shared-screenshot audits, **byte-identical text with distinct images** (catching silent `<|image_pad|>` cross-image aliasing), and accumulating multi-turn GUI trajectories.
   - **`W7-multi-rubric-soak`:** High-throughput multi-tenant cache-pressure soak (opt-in via `--workloads W7`) rotating across a fixed pool of `16` distinct `6,912`-token policy rubrics in `8`-document bursts of unique `384`-token document tails (with deterministic `round_robin` and skewed `zipf` schedules via `generate_multi_rubric_soak_bundles`), measuring steady-state throughput and eviction behavior under fixed session-cache budgets. Pass `--min-requests 384` (3 full passes) or `--min-duration-sec` to rotate past all 16 rubrics.
2. **Composable Workload Suite Presets (`--workloads <preset>`):** Pass `core` (`W1,W2,W3`, matching the default `bench` sweep), `focused` (`W1,W2,W7` — fast 3-workload check spanning short-context latency, 15-branch forking across all 3 question types, and multi-rubric cache pressure), `full-text` (`W1–W5,W7` for text-only models/adapters), or `full` (`W1–W7` for multimodal-capable stacks). Presets compose with individual IDs and deduplicate in order (e.g., `--workloads focused,W6`).
3. **Paired A/B Verification (`decisionx verify --baseline-url ... --candidate-url ...`):** Compares default-off vs. experimental serving flags end-to-end across `W1–W6`, checking max/mean TVD, zero decision flips, and latency regressions per workload.
4. **First `v0.4` Cross-Silicon Results (`BF16` weights):**
   - **NVIDIA H100 80GB (`OmniJev/OneJev1.6-4B`, live HTTP `W1–W6`, 36 bundles / 330 questions):** Gate 1 **PASS** (`max TVD = 0.004985`, `0` flips), Gate 2 **`100%` accuracy** (`0.00121` Brier); in-process `6,912`-token shared-rubric engine check (`cuda_graphs=True`, `fp32` marks): `179.8 → 186.1 d/s` cold (`1.03x`, `1/40` flip), `297.3 → 306.9 d/s` warm new docs (`1.03x`, `0/40` flips, `-94.1%` cache HBM), `383.4 → 306.6 d/s` warm same docs (`0.80x`, `1/40` flip); `cuda_graphs=False` engine baseline `49.7 → 192.3 d/s` cold (`726.0 → 433.8 d/s` warm); `W5` HBM cut `-54%` (`fp32`) / `-67%` (`bf16`); live multimodal `W6` `0.000000` max diff (`0` flips).
   - **NVIDIA H100 80GB multi-rubric cache-pressure soak (in-process engine soak, `W7` geometry, `cuda_graphs=True`, `fp32` marks; not HTTP Gate 1/2):** `OmniJev/OneJev1.6-4B` (`16 GiB` cap) `16`-rubric round-robin steady-state `178.2 → 312.9 d/s` (`1.76x`, `0` vs `326` total evictions, `-74.1%` peak cache, `0/160` sampled flips) and `24`-rubric Zipf (`alpha=0.8`) steady-state `214.8 → 269.6 d/s` (`1.26x`, `0` vs `454` total evictions, `1/160` sampled flip); `OmniJev/OneJev1.6-0.8B` (`8 GiB` cap) `16`-rubric round-robin steady-state `525.4 → 884.0 d/s` (`1.68x`, `0` vs `307` total evictions, `-80.4%` peak cache, `0/160` sampled flips) and `24`-rubric Zipf steady-state `614.9 → 801.9 d/s` (`1.30x`, `0` vs `435` total evictions, `0/160` sampled flips).
   - **Cloud TPU v7x Ironwood (`flide-torchtpu`, custom `gdn_pallas` + `TpuVisionTower`):** `W4` `21.0 → 235.5 d/s/core` (`11.19x`, `0` flips) and `282.6 d/s/chip` full-chip `DP=2` (`9.32x`); `W5` `1.43x` faster (`0` flips); live multimodal `W6` cached screenshot `43.5 → 19.8 ms` (`2.20x` faster, `0.0025` cross-silicon parity vs. H100).

---

## What an Infrastructure Engineer Gets Out of DecisionX

Evaluating hardware and serving software for decision models usually requires piecing together mismatched scripts and unverified throughput claims. DecisionX answers three concrete engineering questions in a single view:

1. **Which accelerator and serving engine wins at my latency budget?** By sweeping valid parallelism layouts and plotting each stack's empirical non-dominated Pareto envelope—**decisions per second per physical chip** against **p95 time to decision**—teams can compare GPUs, TPUs, and engines fairly at any latency regime.
2. **Which exact deployment recipe and chip count should I provision?** Every point on the frontier maps to a verified parallelism, precision, and load configuration, translating directly into cluster sizing and serving flags without guessing where queueing begins.
3. **Do serving optimizations preserve calibrated probabilities?** Every benchmark run is gated by zero-failure reliability, same-precision branch-isolation exactness, measured state-forking efficiency, and a companion public calibration table.

---

## 1. Primer: How System-One Decision Models Work

Modern AI systems combine two complementary patterns: open-ended text generation (writing code, summarizing documents, and multi-step reasoning) and rapid structured judgment (guardrails, routing, multi-rule policy auditing, and agent control loops).

**System-One decision models**—including open-weight families such as Kev and OneJev—are built specifically for structured judgment. Each call provides two inputs: a **shared context** (such as a document, trace, or conversation) and a **bundle of typed questions** (binary checks, multiple-choice selections, and ordinal scores). In a single prefill forward pass with **zero autoregressive decode steps**, the model scores every question and outputs calibrated probabilities.

Modern decision-serving engines accelerate these calls with **exact state forking**:
1. **Shared context pass:** The engine encodes the shared context once into full-attention key-value representations and, for hybrid models, recurrent linear-attention states.
2. **Isolated branch pass:** Every question in the bundle branches from that shared state in parallel under an attention mask that lets each question read the shared context and its own tokens—**never** any sibling question in the bundle.

When implemented cleanly, exact state forking returns the exact same probabilities as evaluating each question completely alone while amortizing the shared context across the entire bundle.

---

## 2. Motivation: Why Existing Benchmarks Leave a Gap

Existing open-source benchmarks serve essential roles, but neither was designed to measure decision-model serving systems under steady-state load:

- **Generative serving benchmarks (such as InferenceX):** Purpose-built for autoregressive text generation, plotting aggregate throughput against per-user decode speed. Because decision models emit zero generated tokens, decode interactivity is undefined, concurrency sweeps on static layouts behave differently from continuous decode batching, and independent-prompt workloads do not exercise intra-request state forking.
- **Capability leaderboards (such as S1MB, JevBench, and SO-Arena):** Establish model intelligence and probability calibration across tasks, but do not normalize throughput to physical chips, sweep parallelism topologies, or test branch isolation under live serving load.

| Dimension | Generative Suites (e.g., InferenceX) | Capability Leaderboards (e.g., S1MB, JevBench) | **DecisionX** |
| :--- | :--- | :--- | :--- |
| **Core Question** | How efficiently does hardware generate text? | How accurate and calibrated is the model? | **How many verified decisions per chip can hardware and engines serve across latency regimes?** |
| **Workload Geometry** | Independent prompts with autoregressive decode | Isolated evaluation examples | **Shared context branching into bundled questions, prefill only** |
| **Primary Trade-Off** | Concurrency vs. per-user decode speed | Accuracy vs. model size | **Parallelism & precision vs. p95 time to decision** |
| **Integrity Check** | Standard generative accuracy evaluations | Task accuracy and calibration | **Same-precision branch-isolation gate + companion calibration table** |

---

## 3. Approach and Design: How DecisionX Works Layer by Layer

```mermaid
flowchart LR
    L1["Layer 1: Factual Workloads<br/>1k/5Q · 4k/15Q · 16k/20Q<br/>Public corpus · 0% cross-req reuse"] --> G1["Layer 3: Gate 1 & Gate 2<br/>Zero failures · Same-precision TVD < 0.02<br/>Cold state-forking · Public S1MB calibration"]
    G1 --> L2["Layer 2: Parallelism & Load Sweep<br/>Sweep TP/DP and concurrency or Poisson rate<br/>Record saturated operating points"]
    L2 --> OUT["Precision-Separated Pareto Envelope<br/>p95 Time to Decision vs. Decisions/sec/Chip"]
```

### Layer 1: Factual Stateless Workloads and Public Data Sources

Like InferenceX, DecisionX reports factual performance curves without prescribing arbitrary latency SLAs. Three stateless text archetypes span short, medium, and long contexts with zero cross-request prefix reuse:
- **Inline Triage:** Short contexts paired with five questions for low-latency guardrails and routing.
- **Multi-Rule Policy Audit:** Medium contexts paired with fifteen questions for compliance, security, and rubric checks.
- **Long-Document Evaluation:** Long contexts paired with twenty questions for deep auditing over contracts, logs, or diffs.

Performance payloads are sliced deterministically from pinned public text corpora using each model's native tokenizer, while accuracy and calibration are always evaluated separately on labeled public suites rather than synthetic performance prompts.

### Layer 2: Parallelism Sweeps and the Hardware Pareto Frontier

Comparing two accelerators at one arbitrary tensor-parallelism setting penalizes whichever chip prefers a different sharding strategy. DecisionX sweeps each platform's valid tensor- and data-parallel layouts across closed-loop saturation or open-loop Poisson arrivals, then plots the outer non-dominated envelope: **p95 time to decision** horizontally (lower is better) against **decisions per second per physical chip** vertically (higher is better). Wider tensor parallelism shifts operating points leftward for lower tail latency; wider data parallelism shifts them upward for maximum per-chip efficiency.

### Layer 3: Precision Separation and the Two-Gate Integrity Contract

To ensure serving optimizations never trade silent probability corruption for speed, DecisionX enforces two mandatory gates and separates BF16 and FP8 results into distinct chart views:
1. **Gate 1 — Non-Bypassable Branch-Isolation Exactness and State-Forking Efficiency:** Before throughput sweeps are certified, every replica evaluates deterministic multi-question bundles both bundled and completely isolated at the same precision (plus correlated-key stress inputs), requiring tight agreement with zero confident top-1 flips. A separate timing-only cold probe measures true state-forking speedup against theoretical token-work reduction without contaminating prefix caches.
2. **Gate 2 — Companion Public Calibration:** Every certified submission publishes ground-truth accuracy, symmetric Brier score, expected calibration error, negative log-likelihood, and high-confidence error rate on labeled public suites alongside optional comparison against a trusted BF16 reference.

---

## 4. Published Cross-Platform Results

Explore the complete reproducible result directories, CSV tables, and calibration reports:
- [**`v0.3` All-Platform & Cross-Engine Summary (8 Accelerators, 1,188 Points, 20 Charts)**](results/v0.3-all-platforms/README.md): Cloud TPU v5e, v6e, and v7x alongside NVIDIA L4, A100-40GB, RTX PRO 6000, H100, and B200 across Flide, [flide-torchtpu 0.3.0](https://pypi.org/project/flide-torchtpu/0.3.0/), and `vllm-torchtpu`. *(Caveat: `vllm-torchtpu` `0.34.0-fork-stageB` rows reflect an in-development, unmerged fork-prefill patch not yet upstreamed into `vllm-project/vllm-torchtpu`.)*
- [**`v0.3` Cloud TPU v5e vs. NVIDIA L4 & A100-40GB (282 Certified Points)**](results/v0.3-wave4-v5e/README.md): 3-trial closed-loop BF16 comparison (`flide 0.2.3` + `flide-torchtpu 0.3.0`), where Cloud TPU v5e leads on decisions per dollar for `OneJev1.6-4B` W2/W3 and `kev-27b` W3 (`2.07x` higher decisions per dollar and `6.05x` lower W3 latency than 4x L4).
- [**`v0.2` Cloud TPU v6e vs. NVIDIA H100 & RTX PRO 6000 (396 Points)**](results/v0.2-wave3-v6e/README.md): 3-trial closed-loop BF16 runs on `HuggingFaceFW/fineweb-edu:sample-10BT` with `S1MB (n=100)` symmetric Brier parity and cold state-forking efficiency.
- [**`v0.1` Cloud TPU v7x vs. NVIDIA B200 Reference (228 Points)**](results/v0.1-reference/README.md): Cross-accelerator and 2x2 Flide vs. vLLM reference baselines.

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

### Key Observed Findings
- **Cross-silicon calibration parity:** On `S1MB (n=100)`, `jaredpalmer/kev-27b` (BF16) scores `99.0%` accuracy (`0.0231` Brier) on Cloud TPU v7x vs. `99.0%` (`0.0230` Brier) on NVIDIA B200; `OmniJev/OneJev1.6-4B` (BF16) scores `91.0%` (`0.1172` Brier) on TPU v7x vs. `91.0%` (`0.1179` Brier) on B200—all passing Gate 1 (`max TVD = 0.0063–0.0128`).[^1]
- **Long-context efficiency and state forking:** Cloud TPU v7x (`flide-torchtpu`) reaches `84–87%` of NVIDIA B200 per-chip throughput on 16k-context W3 (`20.4` vs. `24.2` d/s/c on `kev-27b`; `89.6` vs. `103.2` on `OneJev1.6-4B`) with `16.3x–18.1x` measured state-forking speedup over isolated single-question calls.
- **Cross-engine serving impact:** On `Qwen/Qwen3.5-27B` (`/v1/systemone`, APC ON),[^2] `Flide 0.1.22` outperforms `vLLM 0.34.0` on B200 by `1.56x–3.11x`, and `flide-torchtpu 0.1.0` outperforms baseline `vllm-torchtpu 0.33.0` (`TP=2 DP=4`, [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922)) on TPU v7x by `2.15x–5.60x`.
- **Integrity gate catches live FP8 drift identically across accelerators:** Dynamic per-token FP8 (`--quantize fp8`) exceeded the `0.02` Gate 1 TVD limit on both TPU v7x (`0.0277`) and B200 (`0.0321–0.0401`) and stays cleanly excluded from verified BF16 frontiers.

[^1]: v0.1 reference points used `trials=1`, `32–128` requests/point, and `builtin-public-prose` (12 synthetic paragraphs, exact model tokenization); TPU runs used `flide-tpu serve-dist`. See [results/v0.1-reference/README.md](results/v0.1-reference/README.md) for details.
[^2]: Experimental cross-engine track: all four `Qwen/Qwen3.5-27B` `/v1/systemone` stacks measured bundled-vs-isolated `max TVD` in `0.023–0.061` (above the `0.02` Gate 1 threshold) with `100%` `builtin-triage-10` smoke accuracy; layout/concurrency sweeps differed (`vllm-torchtpu` `TP=2 DP=4` vs. `flide-torchtpu` `TP=1 DP=8`; B200 `vLLM` swept to `c=16` vs. `c=32` on Flide).

---

## 5. Planned & Community Contributions

- **Optional cost and power overlays** (`$/1M decisions` and `decisions/sec/kW`) using transparent public pricing.
- **Expanded architectures and wire adapters** (MoE decision models, vLLM scoring endpoints, and additional hardware baselines).
- **Large-scale multi-replica prefix-affinity routing** sweeps comparing prefix-aware load balancing across DP pools.

---

## 6. Getting Started & Technical Reference

### Quick Start

```bash
pip install -e ".[dev]"

# 1. Verify branch-isolation exactness (max TVD < 0.02) and calibration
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

### Canonical Workload & Gate Specifications

| ID | Archetype | Shared Context | Questions / Bundle | Question Mix |
| :--- | :--- | :---: | :---: | :--- |
| **`W1`** | **Inline Triage** | `1,024` tokens | `5` | 3 binary (`noul`), 2 four-way `choice` |
| **`W2`** | **Multi-Rule Policy Audit** | `4,096` tokens | `15` | 8 binary, 5 `choice`, 2 ordinal `score` |
| **`W3`** | **Long-Document Evaluation** | `16,384` tokens | `20` | 10 binary, 6 `choice`, 4 ordinal `score` |

- **Version 1 Model Roster:** `jaredpalmer/kev-27b` (27B hybrid GDN + full attention) and `OmniJev/OneJev1.6-4B` (4B compact tier).
- **Certification Criteria (`decisionx/v0.2`):** `0` failed/malformed responses; Gate 1 `max TVD < 0.02`, `mean TVD < 0.005`, `0` confident top-1 flips, `0` correlated-key stress errors; Gate 2 exact tokenization + `hotchpotch/S1MB-english-v1` (`n>=100`) reporting `Accuracy`, `symmetric_0_1` Brier (`0.5 * sum_k (p_k - y_k)^2`), `ECE`, `NLL`, and `Confident Error Rate @ p >= 0.9`.

### Repository Layout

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

## License

Apache-2.0 — see [LICENSE](LICENSE).
