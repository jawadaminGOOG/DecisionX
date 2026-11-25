# DecisionX (Experimental Track for InferenceX)

> **Experimental:** This directory provides a thin runner and schema integration for **DecisionX v1**—an open systems and Pareto benchmark standard for native System-One decision models (`jaredpalmer/kev-27b`, `OmniJev/OneJev1.6-4B`) across GPUs, TPUs, and serving engines (`Flide`, `SGLang`, `TorchTPU`).

Full RFC specification and standalone CLI source: `https://github.com/jawadaminGOOG/DecisionX` (see `docs/RFC-001-decisionx.md`).

## Scope (v1)

- **Workloads (stateless, 0% cross-request reuse):**
  - `W1-inline-triage`: `1,024`-token context, `5` bundled questions
  - `W2-policy-audit`: `4,096`-token context, `15` bundled questions
  - `W3-long-doc-eval`: `16,384`-token context, `20` bundled questions
- **Primary Pareto Axes:** `Decisions / sec / Physical Chip` vs. `p95 Time to Decision (ms)`, separated cleanly by precision (`BF16`, `FP8`).
- **Hard Gates:** `0` failed requests + same-precision bundled-versus-isolated `max TVD < 0.01` + companion labeled calibration table.

## Running Locally

```bash
pip install "decisionx @ git+https://github.com/jawadaminGOOG/DecisionX.git"
bash run_decisionx.sh \
  --base-urls http://127.0.0.1:8000 \
  --adapter systemone \
  --accelerator nvidia-b200 \
  --physical-chips 1 \
  --engine flide \
  --model jaredpalmer/kev-27b \
  --precision bf16 \
  --tp 1 --dp 1 \
  --out-dir ./results/b200_flide_tp1
```
