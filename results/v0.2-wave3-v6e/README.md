# DecisionX v0.2 Reference Results — Cloud TPU v6e vs. NVIDIA H100 & RTX PRO 6000 (`Flide 0.2.3`)

> **Reference Integration Run (`decisionx/v0.2` · 3-Trial Closed-Loop Sweeps):** All numbers below were produced end-to-end by the `decisionx` CLI against live serving endpoints locked to **`flide==0.2.3`** (with **`flide-torchtpu==0.2.0`** on Cloud TPU v6e) using `HuggingFaceFW/fineweb-edu:sample-10BT` sliced with exact model tokenization, `0%` cross-request prefix reuse, `trials=3`, `min_duration_sec=20`, and `min_requests=24` (`16` on W3) — **`396` trial points (`132` unique operating points) across 11 configurations with `0` failed requests**.
>
> **Important Harvest Disclosures:**
> - **GPU multi-TP Gate 1 reuse:** During this Wave 3 harvest, `jaredpalmer/kev-27b` `TP=2` and `TP=4` on NVIDIA H100 and GCE G4 (RTX PRO 6000, where `NCCL_P2P_LEVEL=SYS` activates at `TP>1`) inherited the `TP=1` verification JSON (`verify_kev27b_bf16.json`) before per-`(tp, dp, precision)` `--verify-json` provenance enforcement was added to `decisionx bench` and `tests/integration/run_gpu.sh`. Accordingly, GPU `kev-27b` `TP=1`, GPU `OneJev1.6-4B` `TP=1`, and all TPU v6e configurations (`OneJev1.6-4B` `TP=1 DP=4`, `TP=4`, and `kev-27b` `TP=4`) were independently Gate-1-verified, whereas GPU `kev-27b` `TP=2/4` exactness reflects the inherited `TP=1` check rather than independent multi-GPU TVD runs.
> - **Skipped 8-chip config:** `v6e_kev27b_bf16_tp4_dp2` was skipped because the live TPU cluster provided a 4-chip `v6e-4` slice (8 chips required).

---

## 1. BF16 Results — `jaredpalmer/kev-27b`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_dark.png">
  <img alt="DecisionX Summary — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto Frontier — jaredpalmer/kev-27b (BF16)" src="./charts/decisionx_jaredpalmer_kev-27b_bf16_pareto_light.png" width="100%">
</picture>

## 2. BF16 Results — `OmniJev/OneJev1.6-4B`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_dark.png">
  <img alt="DecisionX Summary — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_dark.png">
  <img alt="DecisionX Pareto Frontier — OmniJev/OneJev1.6-4B (BF16)" src="./charts/decisionx_OmniJev_OneJev1_6-4B_bf16_pareto_light.png" width="100%">
</picture>

---

## 3. Per-Chip Throughput, Latency, Exactness & `S1MB` Summary

All peak throughput and single-request latency values below are **medians across 3 independent trials** (`trials=3`, closed-loop sweeps).

| Model | Accelerator · Engine | Configs Swept | W1 Peak / Min p50 | W2 Peak / Min p50 | W3 Peak / Min p50 | Max TVD (Verified Scope) | `S1MB` (`n=100`)[^brier] |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`jaredpalmer/kev-27b`** | `nvidia-h100` · `flide 0.2.3` | `TP=1/2/4`[^gpu-tp] | `46.6` d/s/c (`51.7 ms` TP=4) | `39.3` d/s/c (`154.1 ms` TP=4) | `13.9` d/s/c (`538.2 ms` TP=4) | `0.00923` (`TP=1`) | **`99.0%`** (`0.01511`) |
| **`jaredpalmer/kev-27b`** | `nvidia-rtx-pro-6000` · `flide 0.2.3` | `TP=1/2/4`[^gpu-tp][^nccl] | `26.2` d/s/c (`136.6 ms` TP=4) | `21.2` d/s/c (`456.8 ms` TP=4) | `7.52` d/s/c (`1.64 s` TP=4) | `0.01533` (`TP=1`) | **`99.0%`** (`0.01478`) |
| **`jaredpalmer/kev-27b`** | `tpu-v6e` · `flide-torchtpu 0.2.0` | `TP=4` (`v6e-4`) | `12.8` d/s/c (`118.1 ms` TP=4) | `13.0` d/s/c (`390.5 ms` TP=4) | `5.12` d/s/c (`1.01 s` TP=4) | `0.01676` (`TP=4`) | **`99.0%`** (`0.01493`) |
| **`OmniJev/OneJev1.6-4B`** | `nvidia-h100` · `flide 0.2.3` | `TP=1` | `222.7` d/s/c (`25.2 ms`) | `199.3` d/s/c (`80.6 ms`) | `72.6` d/s/c (`283.1 ms`) | `0.01195` (`TP=1`) | **`91.0%`** (`0.06296`) |
| **`OmniJev/OneJev1.6-4B`** | `nvidia-rtx-pro-6000` · `flide 0.2.3` | `TP=1` | `139.9` d/s/c (`41.8 ms`) | `112.5` d/s/c (`139.4 ms`) | `39.7` d/s/c (`514.0 ms`) | `0.01197` (`TP=1`) | **`91.0%`** (`0.06294`) |
| **`OmniJev/OneJev1.6-4B`** | `tpu-v6e` · `flide-torchtpu 0.2.0` | `TP=1 DP=4`, `TP=4` | `67.8` d/s/c (`36.2 ms` TP=4) | `69.9` d/s/c (`103.5 ms` TP=4) | `30.9` d/s/c (`270.8 ms` TP=4) | `0.00878` (`TP=1/4`) | **`91.0%`** (`0.06327`) |

See [CALIBRATION.md](./CALIBRATION.md) (exactness, calibration, and APC-busted cold state-forking efficiency) and [summary.csv](./summary.csv) (`396` trial rows).

---

## 4. Key Empirical Takeaways & Provenance

1. **Cross-silicon `S1MB (n=100)` parity across all 3 accelerators (`flide==0.2.3`):** `jaredpalmer/kev-27b` achieves **`99.0%` accuracy** with symmetric Brier `0.01478–0.01511` (`Δ ≤ 0.00033` vs. H100) and `0.00%` confident error rate at `p ≥ 0.9` on H100, RTX PRO 6000, and Cloud TPU v6e; `OmniJev/OneJev1.6-4B` achieves **`91.0%` accuracy** with symmetric Brier `0.06294–0.06327` (`Δ ≤ 0.00031`).
2. **TPU v6e ICI vs. PCIe Gen5 G4 at `TP=4` (`kev-27b`):** At `TP=4`, TPU v6e outperforms PCIe Gen5 RTX PRO 6000 (`NCCL_P2P_LEVEL=SYS`) across every workload (`1.21×` W1, `1.50×` W2, `1.65×` W3 throughput; `1.16×–1.62×` lower single-request p50). Conversely, RTX PRO 6000's 96 GB GDDR7 fits `kev-27b` at `TP=1` (`7.52` vs. `5.12` d/s/c on W3), while TPU v6e `TP=4` delivers `1.01 s` W3 p50 vs. `2.68 s` on G4 `TP=1`.
3. **APC-busted cold state-forking efficiency on Cloud TPU v6e:** On W2/W3, TPU v6e delivers **`10.88×` / `16.16×`** cold state-forking speedup on `OneJev1.6-4B` (`87–90%` of theoretical token reduction) and **`12.84×` / `17.80×`** on `kev-27b` (`94–100%` of theoretical).

### Pinned Provenance
- **`jaredpalmer/kev-27b` (`checkpoint_sha`):** `af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf`
- **`OmniJev/OneJev1.6-4B` (`checkpoint_sha`):** `ff7ed7ecce2bfa065b8c88332fe6b634539349a9`
- **Runtime:** `flide==0.2.3` on NVIDIA H100 SXM and GCE G4 (RTX PRO 6000); `flide-torchtpu==0.2.0` (`embedded_engine_version=0.2.3`) on Cloud TPU v6e (`v6e-4`).
- **Corpus & Calibration:** `HuggingFaceFW/fineweb-edu:sample-10BT` (exact tokenization) and `hotchpotch/S1MB-english-v1` (`n=100`, `brier_formula="symmetric_0_1"`).

[^brier]: **Brier formula (`symmetric_0_1`):** DecisionX v0.2 computes multi-class Brier score as `0.5 * sum_k (p_k - y_k)^2`, strictly bounded in `[0, 1]` and equal to `(1 - p_true)^2` for binary (`K=2`) decisions. This is half the unhalved `[0, 2]` multi-class formula used in `v0.1` (`results/v0.1-reference/`), so v0.2 and v0.1 Brier scores are not directly comparable.
[^gpu-tp]: In this Wave 3 harvest, GPU `kev-27b` `TP=2` and `TP=4` sweeps embedded the `TP=1` verification report (`verify_kev27b_bf16.json`). `tests/integration/run_gpu.sh` and `decisionx bench --verify-json` now enforce independent per-`(tp, dp, precision)` verification.
[^nccl]: Multi-GPU (`TP=2`, `TP=4`) on GCE G4 (RTX PRO 6000, PCIe Gen5 without NVLink) requires `NCCL_P2P_LEVEL=SYS` (set automatically by `tests/integration/run_gpu.sh`).

---

## 5. Reproducing These Runs

```bash
# Cloud TPU v6e (flide-torchtpu 0.2.0 + flide 0.2.3)
OUT_DIR=./results/tpu_v6e ./tests/integration/run_tpu_v6e.sh

# NVIDIA H100 SXM or GCE G4 RTX PRO 6000 (flide 0.2.3; auto-detects GPU & NCCL_P2P_LEVEL=SYS)
OUT_DIR=./results/gpu ./tests/integration/run_gpu.sh

# Generate charts, summary.csv, and CALIBRATION.md
decisionx plot --input-dir ./results --out-dir ./report
```
