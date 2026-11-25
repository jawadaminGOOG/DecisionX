# RFC: DecisionX — An Open Systems and Pareto Benchmark Standard for Decision Models

- **Status:** Draft v0.4 (Submitted alongside DecisionX v1 CLI and TPU v7x / NVIDIA B200 integration tests)
- **License:** Apache-2.0
- **Disclaimer:** This is an independent, vendor-neutral open-source proposal and is not affiliated with any formal vendor benchmark program.

---

## Executive Summary

A specialized class of AI models—often called **System-One decision models**—is emerging alongside generative language models for structured judgment tasks such as routing, policy auditing, guardrails, and agent control. Rather than generating prose token by token, decision models read a shared context once and output calibrated probabilities across a bundle of typed questions in a single forward pass.

Today, an infrastructure engineer tasked with serving a decision model in production has no standardized systems benchmark to guide their choices. Generative serving benchmarks are built around autoregressive token decoding, while existing decision-model leaderboards measure model intelligence and calibration rather than accelerator throughput and tail latency.

This RFC defines **DecisionX**: an open, hardware- and engine-neutral systems benchmark for native System-One decision models. For an infrastructure engineer, DecisionX answers three concrete questions in one view:
1. **Which accelerator and serving engine wins at my latency budget?** By plotting each platform's best achievable envelope—**decisions per second per physical chip** against **p95 time to decision**—teams can compare GPUs, TPUs, and serving engines apples to apples at any latency regime.
2. **Which exact parallelism recipe and chip count should I deploy?** Every point on the frontier corresponds to a verified, saturated serving configuration (tensor parallelism, data parallelism, precision, and concurrency knee), translating directly into deployment flags and fleet sizing.
3. **Are serving optimizations genuinely moving the hardware frontier without breaking probabilities?** Every result is gated by zero-failure reliability, same-precision branch-isolation exactness, and a companion public calibration table.

This proposal ships alongside the **DecisionX v1** command-line harness, exactness verifier, and integration tests targeting both Cloud TPU v7x and NVIDIA B200.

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

When implemented correctly, exact state forking produces the exact same probability distribution as evaluating each question completely in isolation, while amortizing the cost of reading the shared context across the entire bundle.

---

## 2. Motivation: Why Current Benchmarks Leave a Systems Gap

An engineering team evaluating accelerators (such as NVIDIA GPUs, AMD GPUs, or Google Cloud TPUs) and serving runtimes (such as Flide, SGLang, or vLLM) for decision models currently has two categories of public benchmarks—and neither captures serving-system performance.

### Why Generative Serving Benchmarks Do Not Transfer

Industry-standard LLM serving suites—most notably SemiAnalysis InferenceX and framework tools like vLLM's serving benchmark—are purpose-built for the physics of autoregressive text generation. Their primary Pareto view plots output throughput per chip against per-user interactivity (tokens generated per second per user).

When applied to prefill-only decision models, three structural mismatches appear:
- **No decode-speed axis:** Decision models emit zero generated tokens, so time per output token and tokens per second per user are undefined.
- **Different concurrency behavior:** In autoregressive serving, increasing concurrency trades decode speed for higher aggregate throughput along a smooth curve. In a prefill-only model on a fixed hardware layout, latency remains nearly constant while idle replicas fill up, then climbs steeply once requests begin queueing. Sweeping concurrency on a single configuration yields a near-vertical wall rather than an informative trade-off curve.
- **Different request geometry:** Standard generative suites evaluate independent prompts, whereas production decision serving centers on **one shared context fanned out across multiple isolated questions**. Measuring how efficiently an engine executes exact state forking requires workloads shaped around multi-question bundles.

### Why Capability Leaderboards Are Complementary, Not Sufficient

The decision-model community already maintains strong capability benchmarks—including the System One Mosaic Benchmark (S1MB), JevBench, and SO-Arena. These benchmarks establish whether a model is accurate and well calibrated across binary, choice, and scoring tasks.

However, capability leaderboards are not designed to measure accelerator efficiency under steady-state load. They do not normalize throughput to physical chips, sweep parallelism configurations, or verify whether serving-layer optimizations preserve branch isolation under concurrency.

### The DecisionX Differentiator

| Dimension | Generative Suites (e.g., InferenceX) | Capability Leaderboards (e.g., S1MB, JevBench) | **DecisionX** |
| :--- | :--- | :--- | :--- |
| **Core Question** | How efficiently does hardware generate text? | How accurate and calibrated is the model? | **How many verified decisions per chip can hardware and engines serve across latency regimes?** |
| **Request Geometry** | Independent prompts with autoregressive decode | Isolated evaluation examples | **Shared context branching into bundled questions, prefill only** |
| **Pareto Lever** | Concurrency vs. decode interactivity | Accuracy vs. model size | **Parallelism & precision vs. p95 time to decision** |
| **Integrity Verification** | Standard LLM evaluation tabs | Task accuracy and calibration | **Same-precision branch-isolation gate + companion calibration table** |

---

## 3. Approach and Design: Building the Benchmark Layer by Layer

DecisionX is structured in four layers, each addressing a specific property of decision-model serving.

### Layer 1: Factual Multi-Question Workloads and Public Data Sources

Like InferenceX, DecisionX does not prescribe arbitrary latency targets or pass/fail SLAs. Instead, it defines **three factual stateless text workload shapes** spanning short, medium, and long contexts, reports the measured latency and throughput objectively, and lets each reader apply their own application budget to the curve:

- **Inline Triage (1,024-token shared context, 5 bundled questions):** Models lightweight, high-frequency checks such as guardrails, routing, and tool gating.
- **Multi-Rule Policy Audit (4,096-token shared context, 15 bundled questions):** Models evaluating a multi-rule rubric—such as compliance policies, security checks, or code review criteria—against a medium-length document in a single pass.
- **Long-Document Evaluation (16,384-token shared context, 20 bundled questions):** Models deep auditing over long logs, contracts, or code diffs, stressing long-context attention and recurrent state kernels.

Every bundle mixes binary, multiple-choice, and ordinal-scoring questions. All version 1 workloads are strictly stateless across requests (zero cross-request prefix reuse) so that intra-request state forking is measured cleanly without conflating it with multi-turn session cache policies.

#### Public Corpus, Deterministic Generation, and Accuracy Validation

DecisionX cleanly separates **performance payloads** from **labeled accuracy evaluation** so that both token lengths and ground-truth labels are reproducible and transparent:

1. **Performance Payloads (Public Real-Text Corpus):** Contexts are sliced deterministically from a pinned, openly licensed public text corpus (such as FineWeb or Wikipedia snapshots, version-pinned and credited in the harness manifest) and truncated to the exact target token length using each model's native tokenizer, paired with deterministic typed question templates. Using real public prose rather than uniform random tokens ensures realistic attention and linear-attention dynamics while maintaining exact length control across engines and accelerators.
2. **Accuracy and Calibration Validation (Labeled Public Suites):** Model quality is never measured on synthetic performance prompts. Instead, the companion calibration check evaluates every submitted precision against established, labeled public suites—specifically a pinned slice of **S1MB (System One Mosaic Benchmark)** and open model evaluation suites such as **Kev's public smoke evaluation set**—measuring ground-truth accuracy, Brier score, expected calibration error (ECE), and high-confidence error rate.

### Layer 2: Operating Point Selection, the Pareto Frontier, and What an Infrastructure Engineer Gets Out of It

A natural question arises when looking at a parallelism sweep: *if DecisionX tests several parallelism configurations and connects them into a curve, what is an infrastructure engineer actually learning?*

The answer is **not** merely "how to tune one chip"—it is **three things at once**:

1. **Fair cross-hardware comparison (the true platform envelope):** Different accelerators have different memory capacities, compute-to-bandwidth ratios, and interconnect topologies. Comparing a GPU and a TPU at the same arbitrary tensor-parallelism setting (for example, forcing both to TP=2) is unfair to whichever chip prefers a different sharding. Sweeping each platform's valid parallelism layouts and taking the **outer upper-left envelope** reveals what each accelerator-plus-engine stack is *actually capable of* across the entire latency spectrum.
2. **Actionable deployment recipe and fleet sizing:** Because every point on a platform's envelope is tied to a concrete configuration (precision, tensor parallelism, data parallelism, and concurrency knee), an engineer who knows their application's latency ceiling simply reads vertically at that latency to see **which platform wins, which exact parallelism recipe to deploy on it, and how many physical chips are needed** to serve target traffic without queueing.
3. **Objective tracking of software and kernel progress:** For serving-engine and compiler engineers, the Pareto envelope acts as a clear scoreboard—showing whether a new attention kernel, linear-attention solver, or FP8 path actually shifts a chip's frontier upward (more throughput) or leftward (lower latency).

Constructing that frontier happens in two clean steps.

#### Step A: Finding the Saturated Knee of One Configuration

Consider a single serving layout—for example, four independent replicas running with data parallelism equal to four.
- At concurrency 1 through 4, each incoming request lands on an idle replica immediately. Latency stays nearly flat while aggregate throughput climbs linearly up to 4x.
- Above concurrency 4 (at concurrency 8, 16, and beyond), all replicas are already busy. Throughput plateaus near its hardware ceiling, while incoming requests wait in a queue and p95 latency climbs proportionally.

The **saturated knee**—where concurrency equals the number of independent replicas—represents the highest throughput that configuration achieves before queueing inflates tail latency. DecisionX records this knee as the configuration's primary operating point, with a light dotted tail to double concurrency to verify stable queueing behavior.

#### Step B: Connecting Knees Across Parallelism to Form the Platform Frontier

Repeating Step A across a platform's tensor-parallel and data-parallel layouts traces the full trade-off curve for that hardware and engine:
- **Wider tensor parallelism** shards model weights across more chips per request, multiplying memory bandwidth per call and shifting the knee leftward toward lower p95 latency.
- **Wider data parallelism** places independent replicas on fewer chips, removing cross-chip communication overhead and shifting the knee upward toward higher **decisions per second per physical chip**.

```mermaid
flowchart LR
    subgraph StepA["Step A: Sweep Concurrency on ONE Config (e.g., DP=4)"]
        direction LR
        C1["c = 1..3<br/>Under-utilized<br/>(Flat latency, low tput)"] --> KNEE["c = DP (4)<br/>SATURATED KNEE<br/>(Peak tput before queueing)"]
        KNEE --> Q["c = 2xDP (8+)<br/>Queueing regime<br/>(Latency climbs, tput flat)"]
    end

    subgraph StepB["Step B: Connect Knees Across Parallelism -> Platform Envelope"]
        direction LR
        TP4["TP=4 Knee<br/>Lowest p95 latency<br/>(Strict-latency recipe)"] --- TP2["TP=2 Knee<br/>Balanced latency<br/>and chip efficiency"]
        TP2 --- DP["TP=1 · DP=N Knee<br/>Peak dec/s per chip<br/>(Max-efficiency recipe)"]
    end

    KNEE ==>|"One knee per<br/>(TP, DP) config"| StepB
```

#### Reading the Output Chart (Illustrative Sketch — Not Measured Data)

When two platforms (or two serving engines on the same chip) are plotted together, an infrastructure engineer reads the chart vertically at their target latency to pick both the **winning stack** and the **exact recipe to deploy**:

```mermaid
xychart-beta
    title "Illustrative DecisionX Frontier: Platform A vs. Platform B (Not Measured Data)"
    x-axis "p95 Time to Decision (ms, Left = Faster)" [120, 180, 240, 360, 500]
    y-axis "Decisions / sec / Physical Chip (Higher = Better)" 0 --> 60
    line "Platform A (TP=4 -> TP=2 -> TP=1 DP=N)" [18, 28, 46, 48, 49]
    line "Platform B (TP=4 -> TP=2 -> TP=1 DP=N)" [12, 22, 34, 38, 39]
```

All primary charts plot **p95 time to decision (horizontal, lower is better)** against **decisions per second per physical accelerator chip (vertical, higher is better)**. Normalizing strictly to physical chips in version 1 keeps the core benchmark focused on hardware and compiler performance without introducing volatile cloud pricing assumptions.

### Layer 3: Precision Separation and the Anti-Cheating Contract

Decision models face two distinct quality risks under aggressive serving optimization: **quantization drift** (where lower-precision weights or states hurt probability calibration) and **branch leakage** (where an engine packs multiple questions into one sequence with text delimiters instead of true state-forking masks, causing questions to subtly influence each other's probabilities).

DecisionX mirrors InferenceX's separation of speed charts from evaluation tables and adds one mandatory serving-exactness gate:

1. **Zero-Failure Enforcement:** Every recorded operating point must finish with zero failed requests, timeouts, or non-finite probability outputs.
2. **Precision-Separated Chart Views:** Following InferenceX, BF16 and FP8 results are presented in separate precision views (with explicit precision labels whenever compared) so lower-precision runs are never silently mixed into higher-precision curves.
3. **Mandatory Same-Precision Branch-Isolation Gate:** Before throughput measurements are accepted, the harness evaluates a deterministic set of multi-question bundles twice at the **same precision**—once as bundled multi-question requests and once as completely independent single-question requests—plus a small repeated-pattern stress set designed to expose numerical instability in linear-attention layers. The maximum Total Variation Distance between bundled and isolated probabilities must stay below **0.01**. Because both passes run at the same precision, this gate strictly tests serving-engine exactness without penalizing quantization formats.
4. **Companion Calibration Table:** Alongside the speed charts, every submitted model and precision reports accuracy, Brier score, expected calibration error, and confident error rate on the labeled public evaluation suites.

### Layer 4: Focused Version 1 Model Roster

To keep version 1 apples-to-apples across accelerators and serving engines, the initial roster focuses strictly on **native System-One decision models** across two architectural tiers:
- **Large Frontier Tier:** `jaredpalmer/kev-27b` (27-billion-parameter hybrid Gated DeltaNet and full-attention pointer-head model).
- **Compact Low-Latency Tier:** `OmniJev/OneJev1.6-4B` (4-billion-parameter System-One model targeting ultra-fast inline triage and high replica density).

---

## 4. Key Features Shipping in DecisionX v1

DecisionX v1 ships directly alongside this RFC as a standalone, installable open-source tool with a thin experimental integration track for InferenceX:

1. **Protocol-Neutral Benchmark Runner:** A single asynchronous client supporting native System-One endpoints (such as Flide and Kev servers) and SGLang's Decisions endpoint, sending identical seeded payloads across engines.
2. **Integrated Exactness and Calibration Verifier:** Automated pre-sweep verification enforcing zero failures, same-precision bundled-versus-isolated branch exactness, correlated-key stability, and companion public-suite calibration reporting.
3. **Deterministic Pareto Plotter:** Automated generation of precision-separated light and dark Pareto charts from canonical JSON submission artifacts, plotting each configuration's saturated knee alongside its double-concurrency queueing tail.
4. **Cross-Hardware Integration Tests:** Reproducible end-to-end integration tests validated against both **Cloud TPU v7x** and **NVIDIA B200** so contributors can verify new engines and hardware targets cleanly from day one.

---

## 5. Example: How an Infrastructure Engineer Uses DecisionX

DecisionX turns a complex matrix of accelerators, serving engines, and parallelism flags into concrete infrastructure decisions.

Consider an infrastructure engineer preparing to deploy a 27-billion-parameter System-One model across two internal services with very different latency profiles:

1. **Choosing hardware and recipe for a latency-sensitive service (Inline Guardrail):** Because this service sits on the synchronous path of a user-facing application, the engineer opens the **Inline Triage** chart for their required precision, locates their latency ceiling on the horizontal axis, and reads upward across platforms. The highest curve at that point tells them **which accelerator and serving engine wins** at that latency, and hovering or inspecting that knee gives them **the exact tensor-parallel recipe and per-chip capacity** to provision.
2. **Sizing a fleet for a throughput-sensitive service (Background Compliance Audit):** This service evaluates fifteen policy rules over four-thousand-token documents asynchronously, where maximizing decisions per chip drives fleet efficiency. On the **Multi-Rule Policy Audit** chart, the engineer looks toward the upper-right knee—typically data-parallel single-chip replicas—reads the peak decisions per second per chip, and divides their target peak traffic by that number to size the cluster without guessing or accidentally running in the queueing regime.
3. **Auditing probability integrity before rollout:** Before adopting a winning engine or FP8 recipe, the engineer checks that the submission passed the **same-precision branch-isolation gate** (proving bundled questions match isolated evaluation within 0.01 Total Variation Distance) and reviews the **companion calibration table** to confirm Brier score and high-confidence error rate stayed intact on labeled public evaluations.

For serving-engine and compiler teams (across Flide, SGLang, vLLM, and accelerator backends), the exact same charts serve as a regression and hill-climbing scoreboard—making it immediately visible when a new kernel or sharding strategy expands a chip's Pareto envelope.

---

## 6. Planned for Version 2

Version 1 intentionally keeps the benchmark focused on stateless text bundles and per-chip hardware throughput. The following capabilities are consolidated for **DecisionX v2**:

- **Multi-Turn Incremental Agent Sessions:** Benchmarking growing multi-turn traces (for example, 1k to 32k tokens across turns with high prefix reuse) with explicitly standardized concurrent session counts and cache-memory rules to measure prefix and recurrent-state caching fairly under realistic eviction pressure.
- **Multimodal Decision Workloads:** Image and UI-screenshot triage archetypes for multimodal System-One models such as OneJev.
- **Economic and Power Overlays:** Optional secondary views normalizing throughput by transparent public cloud pricing (cost per million decisions) and datacenter power draw (decisions per second per kilowatt).
- **Expanded Model and Adapter Coverage:** Adding mixture-of-experts decision architectures (such as Gemma-4 decision models), additional wire adapters (such as vLLM scoring endpoints), and optional cross-precision overlay views.

---

## 7. Areas Open to Community Contribution

DecisionX is designed as an open, collaborative standard. Contributions are especially welcome in four areas:

- **Verification and Stress Suites:** Expanding the branch-isolation test set and correlated-key numerical stress cases to catch subtle kernel edge cases across new architectures.
- **Public Calibration Slices:** Contributing standardized adapters for additional open, labeled System-One evaluation datasets alongside S1MB and Kev's evaluation suite.
- **Serving Engine Adapters:** Adding and maintaining clean wire adapters for additional runtimes as native decision endpoints evolve across the ecosystem.
- **Verified Hardware Baselines:** Submitting reproducible operating points and integration test coverage across additional GPU, TPU, and custom AI accelerator families.

---

## Appendix: Version 1 Technical Reference

### Workload Matrix
| Archetype | Shared Context | Questions per Bundle | Question Mix | Cross-Request Reuse |
| :--- | :---: | :---: | :--- | :---: |
| Inline Triage | 1,024 tokens | 5 | 3 binary, 2 four-way choice | 0% |
| Multi-Rule Policy Audit | 4,096 tokens | 15 | 8 binary, 5 choice, 2 ordinal score | 0% |
| Long-Document Evaluation | 16,384 tokens | 20 | 10 binary, 6 choice, 4 ordinal score | 0% |

### Mandatory Submission Gates
| Gate | Requirement | Scope |
| :--- | :--- | :--- |
| Reliability | Zero failed, timed-out, or non-finite responses | Every operating point |
| Branch Isolation | Maximum Total Variation Distance below 0.01 (bundled vs. isolated) | Same precision, before sweep |
| Calibration | Accuracy, Brier score, ECE, and confident error rate at p ≥ 0.9 | Companion table on labeled public suites |

### Canonical Result Record (One JSON File per Operating Point)
- **Environment:** Schema version, accelerator identifier, physical chip count, topology, serving engine name and version, protocol adapter.
- **Configuration:** Model identifier, weight and state precision, tensor parallelism, data parallelism, expert parallelism (if applicable).
- **Workload & Performance:** Archetype name, context length, questions per bundle, concurrency level, completed and failed request counts, total and per-chip decisions per second, and p50/p95/p99 latency in milliseconds.
- **Verification Gates:** Measured maximum Total Variation Distance, pass/fail flag, calibration dataset name, accuracy, Brier score, expected calibration error, and confident error rate.
