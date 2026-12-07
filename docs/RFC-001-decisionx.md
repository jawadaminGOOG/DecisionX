# RFC: DecisionX — An Open Systems and Pareto Benchmark Standard for Decision Models

- **Status:** Draft v0.6 (Submitted alongside DecisionX v0.2 CLI, Cloud TPU v6e / H100 / RTX PRO 6000 results, and TPU v7x / B200 reference results)
- **License:** Apache-2.0
- **Disclaimer:** This is an independent, vendor-neutral open-source proposal and is not affiliated with any formal vendor benchmark program.

---

## Executive Summary

A specialized class of AI models—often called **System-One decision models**—is emerging alongside generative language models for structured judgment tasks such as routing, policy auditing, guardrails, and agent control. Rather than generating prose token by token, decision models read a shared context once and output calibrated probabilities across a bundle of typed questions in a single forward pass.

Today, an infrastructure engineer tasked with serving a decision model in production has no standardized systems benchmark to guide their choices. Generative serving benchmarks are built around autoregressive token decoding, while existing decision-model leaderboards measure model intelligence and calibration rather than accelerator throughput and tail latency.

This RFC defines **DecisionX**: an open, hardware- and engine-neutral systems benchmark for native System-One decision models. For an infrastructure engineer, DecisionX answers three concrete questions in one view:
1. **Which accelerator and serving engine wins at my latency budget?** By plotting each platform's empirical non-dominated envelope—**decisions per second per physical chip** against **p95 time to decision**—teams can compare GPUs, TPUs, and serving engines apples to apples across every latency regime.
2. **Which exact deployment configuration should I run?** Every point on the frontier maps to a concrete, verified serving recipe (tensor parallelism, data parallelism, precision, and load operating point), translating directly into deployment flags and fleet sizing.
3. **Are serving optimizations genuinely moving the frontier without degrading probabilities?** Every certified result is guarded by zero-failure reliability, branch-isolation exactness, measured state-forking efficiency, and public calibration validated against a trusted BF16 reference.

This proposal ships alongside the **DecisionX v1** command-line harness, exactness and calibration verifier, empirical Pareto plotter, and end-to-end integration tests targeting both Cloud TPU v7x and NVIDIA B200.

---

## 1. Primer: How Decision Models Work

Modern AI workloads increasingly split across two complementary patterns: open-ended generation (often called System-Two reasoning and text synthesis) and rapid, structured judgment (System-One decision making).

Generative language models excel at open-ended synthesis—writing code, summarizing documents, holding conversations, and reasoning step by step through complex problems. Alongside those generative calls, many production software workflows also need fast, structured evaluations over a piece of context:
- Does a support ticket or user prompt match any of several safety or compliance criteria?
- Which downstream tool or workflow branch should an agent invoke next?
- How should an incoming document, pull request, or alert be categorized or scored across a fixed rubric?

**Decision models**—including open-weight families such as Kev and OneJev, as well as commercial System-One endpoints—are architected specifically for this structured judgment pattern. Instead of decoding output text one token at a time, they combine a transformer or hybrid recurrent backbone with a lightweight **pointer or classification head** that reads hidden states in a single prefill forward pass.

### Core Mechanics of a Decision Call

A single decision request contains two parts:
1. **A shared context (the state):** A document, conversation log, code diff, or system trace.
2. **A bundle of typed questions:** Typically five to twenty structured judgments evaluated against that shared context, spanning binary checks (true/false or yes/no), multiple-choice selections over a fixed option list, and ordinal scores across a defined scale.

In a single forward pass—with **zero autoregressive decode steps**—the model scores every question and returns a calibrated probability distribution over its options.

### Exact State Forking: The Key Serving Primitive

Because every question in a bundle refers to the same shared context, recomputing the full context once per question wastes the vast majority of accelerator compute. Modern decision-serving engines (such as OmniJev's Flide, which reports substantial speedups over per-question recomputation on public multi-question benchmarks like QuALITY) use **exact state forking**:

1. **Shared context pass:** The engine runs the shared context through the backbone once, producing the full-attention key-value cache and, for hybrid models like Qwen3.5 or Kev, the recurrent linear-attention state.
2. **Isolated branch pass:** Each question in the bundle forks from that shared state and runs in parallel using an attention mask that allows every question to see the shared context and its own tokens, **never** the other questions in the bundle.

When implemented correctly, exact state forking produces the same probability distribution as evaluating each question completely in isolation, while amortizing the cost of reading the shared context across the entire bundle. For example, evaluating sixteen questions over a four-thousand-token context independently processes roughly eleven times as many tokens as a single forked pass—eliminating over ninety percent of redundant token work in theory.

---

## 2. Motivation: Why Current Benchmarks Leave a Systems Gap

An engineering team evaluating accelerators (such as NVIDIA GPUs, AMD GPUs, or Google Cloud TPUs) and serving runtimes (such as Flide, SGLang, or vLLM) for decision models currently has two categories of public benchmarks—and neither captures serving-system performance.

### Why Generative Serving Benchmarks Do Not Transfer

Industry-standard LLM serving suites—most notably SemiAnalysis InferenceX and framework tools like vLLM's serving benchmark—are purpose-built for the physics of autoregressive text generation. Their primary Pareto view plots output throughput per chip against per-user interactivity (tokens generated per second per user).

When applied to prefill-only decision models, three structural mismatches appear:
- **No decode-speed axis:** Decision models emit zero generated tokens, so time per output token and tokens per second per user are undefined.
- **Different batching and parallelism dynamics:** In autoregressive serving, increasing concurrency smoothly trades per-user decode speed for higher aggregate throughput. In prefill-only decision serving, throughput and tail latency depend simultaneously on **tensor parallelism** (how aggressively weights are sharded to shrink single-request latency), **data parallelism** (independent replicas), and **dynamic cross-request batching** (how well an engine packs concurrent prefill and branch work onto compute units before queueing sets in).
- **Different request geometry:** Standard generative suites evaluate independent prompts, whereas production decision serving centers on **one shared context fanned out across multiple isolated questions**. Measuring how effectively an engine executes exact state forking requires workloads built around multi-question bundles and a direct measurement of forking efficiency.

### Why Capability Leaderboards Are Complementary, Not Sufficient

The decision-model community already maintains strong capability benchmarks—including the System One Mosaic Benchmark (S1MB), JevBench, and SO-Arena. These benchmarks establish whether a model is accurate and well calibrated across binary, choice, and scoring tasks.

However, capability leaderboards are not designed to measure accelerator efficiency under steady-state load. They do not normalize throughput to physical chips, sweep parallelism and arrival rates, or verify whether serving-layer optimizations preserve branch isolation and reference quality under load.

### The DecisionX Differentiator

| Dimension | Generative Suites (e.g., InferenceX) | Capability Leaderboards (e.g., S1MB, JevBench) | **DecisionX** |
| :--- | :--- | :--- | :--- |
| **Core Question** | How efficiently does hardware generate text? | How accurate and calibrated is the model? | **How many verified decisions per chip can hardware and engines serve across latency regimes?** |
| **Request Geometry** | Independent prompts with autoregressive decode | Isolated evaluation examples | **Shared context branching into bundled questions, prefill only** |
| **Pareto Lever** | Concurrency vs. decode interactivity | Accuracy vs. model size | **Empirical frontier across parallelism, batching, and arrival rate vs. p95 time to decision** |
| **Integrity Verification** | Standard LLM evaluation tabs | Task accuracy and calibration | **Mandatory branch-isolation exactness + state-forking efficiency + BF16-referenced calibration** |

---

## 3. Approach and Design: Building the Benchmark Layer by Layer

DecisionX is structured in four layers, each addressing a specific systems property of decision-model serving.

### Layer 1: Factual Workloads, Cache Hygiene, and Serving Modes

Like InferenceX, DecisionX does not prescribe arbitrary latency targets or pass/fail SLAs. Instead, it defines **three factual stateless text workload archetypes** spanning short, medium, and long contexts, reports measured latency and throughput objectively, and lets each reader apply their own application budget to the frontier:

- **Inline Triage (1,024-token shared context, 5 bundled questions):** Models lightweight, high-frequency checks such as guardrails, routing, and tool gating.
- **Multi-Rule Policy Audit (4,096-token shared context, 15 bundled questions):** Models evaluating a multi-rule rubric—such as compliance policies, security checks, or code review criteria—against a medium-length document in a single pass.
- **Long-Document Evaluation (16,384-token shared context, 20 bundled questions):** Models deep auditing over long logs, contracts, or code diffs, stressing long-context attention and recurrent state kernels.

Every bundle mixes binary, multiple-choice, and ordinal-scoring questions. All version 1 workloads are strictly stateless across requests (**zero cross-request prefix reuse**) so that intra-request state forking is measured cleanly without conflating it with multi-turn session caching.

#### Public Corpus, Exact Tokenization, and Cache-Contamination Prevention

DecisionX cleanly separates **performance payloads** from **labeled accuracy evaluation** and enforces strict hygiene rules for certified submissions:

1. **Performance Payloads (Public Corpus & Exact Tokenization):** Contexts are sliced deterministically from an openly licensed Hugging Face prose stream (`fineweb` / `wikipedia`) or the harness's built-in `builtin-public-prose` set (12 synthetic prose paragraphs used in the v0.1 reference runs) and truncated to the exact target token length using each model's tokenizer. Runs without exact tokenization are flagged as experimental and excluded from certified comparisons.
2. **Disjoint Warmup and Measurement Datasets:** Warmup requests and every individual sweep point (across workloads, concurrency levels, arrival rates, and repeated trials) draw from strictly disjoint random seeds and unique record headers. This prevents prefix-caching engines from scoring artificial cross-request cache hits during stateless sweeps.
3. **Two Complementary Serving Modes:** Inspired by established systems benchmarks without imposing application-specific SLAs, DecisionX supports both:
   - **Online Mode (Open-Loop Poisson Arrivals):** Dispatches requests on a Poisson arrival schedule across target arrival rates, eliminating coordinated omission so p95 and p99 latencies reflect true queueing behavior under bursty production traffic.
   - **Offline / Saturation Mode (Closed-Loop Concurrency Sweep):** Sweeps fixed concurrency ladders across minimum steady-state duration windows and repeated trials to measure peak sustained throughput and per-chip efficiency.
4. **Accuracy and Calibration Validation (Labeled Public Suites):** Model quality is never measured on performance prompts. Instead, `decisionx verify` evaluates established labeled public suites—including binary, multiple-choice, and ordinal-scoring splits of **S1MB (System One Mosaic Benchmark)**—measuring agreement with S1MB target labels, symmetric `[0, 1]` Brier score (`0.5 * sum_k (p_k - y_k)^2`, logged in `brier_formula="symmetric_0_1"`), expected calibration error (ECE), negative log-likelihood, and high-confidence error rate. In `decisionx/v0.2`, `certified` status requires exact tokenization plus full `S1MB (n >= 100)` calibration (while `builtin-triage-10` remains available for offline smoke checks and experimental runs).

### Layer 2: Empirical Pareto Selection and What an Infrastructure Engineer Gets Out of It

A natural question arises when looking at a multi-dimensional sweep: *if DecisionX tests several parallelism layouts and load levels and connects them into a curve, what is an infrastructure engineer actually learning?*

The answer is **three concrete engineering outcomes in one view**:

1. **Fair cross-hardware comparison (the true platform envelope):** Different accelerators and serving engines saturate differently. Some engines run lockstep per-replica execution where throughput peaks right as concurrency matches data parallelism; others use dynamic continuous batching where a single replica gains substantial throughput as concurrent requests pack together. Rather than prescribing a single fixed concurrency rule, DecisionX sweeps concurrency or arrival rate independently across every valid parallelism layout and computes the **empirical non-dominated Pareto frontier** across all verified operating points.
2. **Actionable deployment recipe and fleet sizing:** Every point on a platform's empirical frontier is tagged with its exact configuration (precision, tensor parallelism, data parallelism, and concurrency or arrival rate). An engineer who knows their application's latency ceiling reads vertically at that latency to see **which accelerator and engine wins, which exact sharding recipe to deploy, and how many physical chips are needed** to carry peak traffic safely.
3. **Objective tracking of software and kernel progress:** For serving-engine and compiler teams, the frontier acts as a clear scoreboard—showing whether a new attention kernel, linear-attention solver, continuous batcher, or quantization path shifts a chip's envelope upward (more throughput) or leftward (lower tail latency).

```mermaid
flowchart LR
    subgraph Sweep["Step A: Sweep Valid (TP, DP, Load) Operating Points"]
        direction TB
        L1["Low Load / Wide TP<br/>Lowest p95 latency<br/>(Strict-latency regime)"]
        L2["Dynamic Batching & Balanced TP<br/>Rising throughput with<br/>moderate latency trade-off"]
        L3["High Load / Wide DP<br/>Peak dec/s per chip<br/>(Max-efficiency regime)"]
    end

    subgraph Filter["Step B: Empirical Pareto Extraction"]
        direction LR
        GATE["Enforce Hard Gates<br/>0 failures + Exactness<br/>+ Reference Quality"] --> ENV["Keep Strictly<br/>Non-Dominated Points<br/>Across All (TP, DP, c)"]
    end

    L1 --> GATE
    L2 --> GATE
    L3 --> GATE
    ENV ==> OUT["Platform Frontier Curve<br/>Every point labeled with<br/>exact (TP, DP, load) recipe"]
```

#### Reading the Output Chart (Illustrative Sketch — Not Measured Data)

When two platforms (or two serving engines on the same chip) are plotted together, bold lines trace each stack's empirical non-dominated closed-loop (`c >= DP`) frontier with tensor parallelism encoded by marker shape:

```mermaid
xychart-beta
    title "Illustrative DecisionX Empirical Frontier: Platform A vs. Platform B (Not Measured Data)"
    x-axis "p95 Time to Decision (ms, Left = Faster)" [60, 120, 200, 350, 500]
    y-axis "Decisions / sec / Physical Chip (Higher = Better)" 0 --> 90
    line "Platform A Empirical Frontier" [35, 58, 74, 82, 85]
    line "Platform B Empirical Frontier" [20, 34, 44, 48, 49]
```

All primary charts plot **p95 time to decision (horizontal, lower is better)** against **decisions per second per physical accelerator chip (vertical, higher is better)**. Normalizing strictly to physical chips in version 1 keeps the core benchmark focused on hardware and compiler performance without introducing volatile cloud pricing assumptions.

### Layer 3: Precision Separation, Certification Tiers, and the Anti-Cheating Contract

Decision models face three distinct integrity risks under aggressive serving optimization: **branch leakage** (packing multiple questions into one sequence without true isolation masks so questions influence each other), **quantization or kernel degradation** (where both bundled and isolated paths degrade together relative to the original checkpoint), and **unverified bypasses** (omitting checks or testing only one replica).

DecisionX separates **Certified** results from **Experimental** runs and enforces four mandatory safeguards:

1. **Zero-Failure and Strict Probability Validation:** Every operating point must finish with zero failed requests, timeouts, non-finite outputs, malformed option sets, or unnormalized probability sums.
2. **Precision-Separated Chart Views:** Following InferenceX, BF16 and FP8 results are presented in separate precision views (grouped cleanly by accelerator, engine, and engine version) so lower-precision or incompatible engine builds are never silently pooled together.
3. **Mandatory Same-Precision Branch-Isolation Gate and State-Forking Efficiency:** Before any certified sweep is accepted, the harness evaluates every requested workload twice at the **same precision**—once as bundled multi-question requests and once as isolated single-question requests—spot-checks every data-parallel replica endpoint, and runs a repeated-pattern stress set designed to expose linear-attention numerical instability.
   - To pass, every replica must show **zero confident top-1 prediction flips**, **zero non-finite stress outputs**, **mean Total Variation Distance below 0.005**, and **maximum Total Variation Distance below 0.02**.[^tvd] Skipping verification excludes runs from default verified plots.

[^tvd]: *Threshold history:* The initial draft specified `0.01`; empirical BF16 TP=4 / DP=8 runs showed `0.012–0.013` max TVD from BF16 reduction-order variance with identical `S1MB (n=100)` accuracy (`99.0%`) and Brier (`0.0231` vs `0.0230`), while dynamic FP8 measured `0.028+`. Version 0.1 therefore sets the default to `0.02`.
   - Using the bundled and isolated timings, DecisionX also reports **State-Forking Efficiency**: the measured end-to-end speedup of bundled execution versus independent single-question calls, paired with a separate timing-only APC-busted **`ColdProbe`** (mutating the fixed-width record hash in place so prefix caches cannot mask isolated prefill cost while discarding salted probabilities from Gate 1 TVD), compared directly against theoretical token-work reduction. This exposes how effectively an engine exploits state sharing rather than only measuring raw chip speed.
4. **Companion Calibration and Trusted BF16 Reference Check:** Alongside the speed charts, every certified model and precision reports accuracy, Brier score, expected calibration error, negative log-likelihood, and confident error rate on labeled public suites. Optimized or quantized engines can additionally be gated against a pinned **trusted BF16 reference evaluation** (bounding accuracy drop and Brier score regression), ensuring that an engine cannot pass branch isolation simply by being equally wrong on both bundled and isolated calls.

### Layer 4: Focused Version 1 Model Roster

To keep version 1 apples-to-apples across accelerators and serving engines, the initial roster focuses strictly on **native System-One decision models** across two architectural tiers:
- **Large Frontier Tier:** `jaredpalmer/kev-27b` (27-billion-parameter hybrid Gated DeltaNet and full-attention pointer-head model).
- **Compact Low-Latency Tier:** `OmniJev/OneJev1.6-4B` (4-billion-parameter System-One model targeting ultra-fast inline triage and high replica density).

---

## 4. Key Features Shipping in DecisionX v1

DecisionX v1 ships directly alongside this RFC as a standalone, installable open-source benchmark suite with a thin experimental integration track for InferenceX:

1. **Protocol-Neutral Closed-Loop and Open-Loop Runner:** A single asynchronous client supporting native System-One endpoints (such as Flide, `flide-torchtpu`, Kev, and vLLM `/v1/systemone` servers) and SGLang's Decisions endpoint, with disjoint warmup/sweep seeds, duration-based steady-state windows, repeated trials, open-loop Poisson arrivals, and optional raw per-request latency export.
2. **Non-Bypassable Exactness, State-Forking, and Calibration Verifier:** Automated multi-replica verification enforcing strict probability validation, branch-isolation exactness, correlated-key stability, measured state-forking speedup, labeled S1MB calibration (binary, choice, and ordinal score), and optional BF16 reference-quality checks.
3. **Empirical Pareto Plotter:** Automated generation of precision-separated light and dark summary and Pareto charts from canonical JSON artifacts, extracting the true non-dominated closed-loop (`c >= DP`) frontier across verified parallelism and load configurations.
4. **Cross-Hardware Integration Tests and Reference Runs:** Reproducible end-to-end integration recipes validated across Cloud TPU v7x, Cloud TPU v6e, NVIDIA B200, NVIDIA H100, and NVIDIA RTX PRO 6000 (see [`results/v0.2-wave3-v6e/README.md`](../results/v0.2-wave3-v6e/README.md) and [`results/v0.1-reference/README.md`](../results/v0.1-reference/README.md)) so contributors can test new engines and accelerators cleanly from day one.

---

## 5. Example: How an Infrastructure Engineer Uses DecisionX

DecisionX turns a complex matrix of accelerators, serving engines, batching policies, and sharding flags into concrete infrastructure decisions.

Consider an infrastructure engineer preparing to deploy a 27-billion-parameter System-One model across two internal services with very different latency profiles:

1. **Choosing hardware and recipe for a latency-sensitive service (Inline Guardrail):** Because this service sits on the synchronous path of a user-facing application, the engineer opens the **Inline Triage** empirical frontier for their required precision, locates their latency ceiling on the horizontal axis, and reads upward across platforms. The highest curve at that point identifies **which accelerator and serving engine wins** at that latency, and the point's label specifies **the exact tensor-parallel and load operating recipe** to deploy.
2. **Sizing a fleet for a throughput-sensitive service (Background Compliance Audit):** This service evaluates fifteen policy rules over four-thousand-token documents asynchronously, where maximizing verified decisions per chip drives fleet efficiency. On the **Multi-Rule Policy Audit** chart, the engineer looks toward the upper-right region of the frontier, reads the sustained decisions per second per chip, and inspects the **State-Forking Efficiency** table to verify the serving engine is amortizing shared context cleanly rather than bottlenecking on kernel or scheduling overhead.
3. **Auditing probability integrity before rollout:** Before adopting a winning engine or lower-precision configuration, the engineer confirms the run carries **Certified** status—verifying exact tokenization, all-replica branch isolation, and zero calibration regression relative to the trusted BF16 reference on labeled public suites.

For serving-engine and compiler teams (across Flide, SGLang, vLLM, and accelerator backends), the exact same frontier and state-forking efficiency tables serve as a regression and optimization scoreboard.

---

## 6. Planned for Version 2

Version 1 establishes the core stateless benchmark, empirical Pareto methodology, and certification harness. The following capabilities are consolidated for **DecisionX v2**:

- **Stateful Multi-Turn Agent Sessions:** Benchmarking growing multi-turn agent traces (for example, 1k to 32k tokens across sequential turns with high prefix reuse) under standardized concurrent session counts and cache-memory rules to measure prefix and recurrent-state caching fairly under realistic eviction pressure.
- **Isolated Microbenchmark & Decision-Inference Roofline Suite:** Sweeping context length, question fan-out, branch token length, and answer-option count independently around a reference point—paired with memory-bandwidth, compute-utilization, and state-movement instrumentation to explain *why* specific architectures and kernels win.
- **Multimodal Decision Workloads:** Image and UI-screenshot triage archetypes for multimodal System-One models.
- **Economic and Power Overlays:** Optional secondary views normalizing verified throughput by transparent public cloud pricing (cost per million decisions) and datacenter power draw (decisions per second per kilowatt).
- **Expanded Model and Adapter Coverage:** Adding mixture-of-experts decision architectures (such as Gemma-4 decision models), additional wire adapters (such as vLLM scoring endpoints), and optional quality-matched comparison tracks.

---

## 7. Areas Open to Community Contribution

DecisionX is designed as an open, collaborative standard. Contributions are especially welcome in four areas:

- **Verification and Reference Suites:** Expanding correlated-key stress tests, trusted BF16 reference baselines, and standardized adapters for additional open, labeled System-One evaluation datasets alongside S1MB.
- **State-Forking & Roofline Instrumentation:** Refining analytical token-work models and hardware-counter telemetry across hybrid linear-attention and full-attention architectures.
- **Serving Engine Adapters:** Adding and maintaining clean wire adapters as native decision endpoints mature across Flide, SGLang, vLLM, and accelerator-native runtimes.
- **Certified Hardware Baselines:** Submitting reproducible certified operating points across additional GPU, TPU, workstation, and custom AI accelerator families.

---

## Appendix: Version 1 Technical Reference

### Workload Matrix
| Archetype | Shared Context | Questions per Bundle | Question Mix | Cross-Request Reuse |
| :--- | :---: | :---: | :--- | :---: |
| Inline Triage | 1,024 tokens | 5 | 3 binary, 2 four-way choice | 0% |
| Multi-Rule Policy Audit | 4,096 tokens | 15 | 8 binary, 5 choice, 2 ordinal score | 0% |
| Long-Document Evaluation | 16,384 tokens | 20 | 10 binary, 6 choice, 4 ordinal score | 0% |

### Mandatory Certification Gates
| Gate | Requirement | Scope |
| :--- | :--- | :--- |
| Reliability & Wire Validity | Zero failed, timed-out, non-finite, or unnormalized responses; exact expected option keys | Every operating point |
| Branch Isolation (Gate 1) | `max TVD < 0.02`, `mean TVD < 0.005`, `0` confident top-1 flips, `0` stress failures (bundled vs. isolated) | Same precision, all DP replicas, before sweep |
| State-Forking Efficiency | Measured bundled speedup vs. sum of isolated single-question calls, APC-busted `ColdProbe` speedup, and theoretical token reduction | Reported alongside Gate 1 |
| Calibration & Reference Quality (Gate 2) | Accuracy, symmetric `[0, 1]` Brier score (`brier_formula="symmetric_0_1"`), ECE, NLL, and confident error rate at `p >= 0.9` on full `S1MB (n >= 100)` (required for `decisionx/v0.2` `certified`); optional delta bound vs. trusted BF16 reference | Companion table per model and precision |
| Tokenization & Cache Hygiene | Disjoint warmup and per-point seeds; exact model tokenization required for `certified` tier | Every certified sweep |

### Canonical Result Record (One JSON File per Operating Point)
- **Provenance & Certification:** Schema version, UTC timestamp, certification tier (`certified` or `experimental`), accelerator identifier, physical chip count, topology, serving engine name, version, optional commit SHA and container digest, protocol adapter, model identifier, checkpoint and tokenizer hashes, and weight/state precision.
- **Configuration & Load:** Tensor, data, and expert parallelism; workload archetype, context length, exact-tokenization flag, questions per bundle, load mode (`closed_loop` or `open_loop`), concurrency or Poisson arrival rate, trial index, minimum duration, and disjoint random seed.
- **Performance:** Completed and failed request counts, wall time, total and per-chip decisions per second, records per second per chip, p50/p95/p99/mean latency in milliseconds, and optional raw per-request latencies.
- **Verification Gates:** Reliability flag, multi-replica exactness metrics (`max_tvd`, `mean_tvd`, `top1_moved_count`, stress counts, state-forking efficiency), calibration metrics, and optional BF16 reference-quality comparison.
