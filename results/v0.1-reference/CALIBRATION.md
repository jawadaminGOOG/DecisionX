# DecisionX Companion Calibration & Exactness Table

> Smoke calibration (`builtin-triage-10`, `n=10`) embedded during sweeps; full `S1MB (n=100)` results are in [README.md](./README.md). Gate 1 threshold: `max TVD < 0.02`, `mean TVD < 0.005`.

| Model | Precision | Accelerator | Engine | Max / Mean TVD | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | 0.00850 / 0.00124 | `builtin-triage-10` (10) | 100.0% | 0.00117 | 0.0292 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | 0.00629 / 0.00116 | `builtin-triage-10` (10) | 100.0% | 0.00120 | 0.0294 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | 0.02347 / 0.00302 (>0.02) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0031 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `vllm 0.34.0` | 0.03796 / 0.00401 (>0.02) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0029 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | 0.04165 / 0.00287 (>0.02) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0030 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.33.0` | 0.06146 / 0.00612 (>0.02) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0030 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | 0.01122 / 0.00145 | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0096 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | 0.00771 / 0.00121 | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0095 | 0.00% |

## State-Forking Efficiency (Bundled vs. Sum of Isolated `Q=1` Calls)

> Note: Theoretical token reduction in this v0.1 table used the 128-token analytical branch estimate (which can yield ratios >100%); the harness now computes it directly from server-reported `usage.input_tokens`.

| Model | Accelerator | Engine | Workload | Q | Bundled Mean | Isolated Sum | Measured Speedup | Theoretical Token Reduction | Forking Efficiency |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `nvidia-b200` | `flide` | `W1-inline-triage` | 5 | 20.6 ms | 79.7 ms | **3.88x** | 3.46x | 112.0% |
| `OmniJev/OneJev1.6-4B` | `nvidia-b200` | `flide` | `W2-policy-audit` | 15 | 63.9 ms | 742.0 ms | **11.62x** | 10.53x | 110.3% |
| `OmniJev/OneJev1.6-4B` | `nvidia-b200` | `flide` | `W3-long-doc-eval` | 20 | 194.8 ms | 3205.1 ms | **16.45x** | 17.43x | 94.4% |
| `OmniJev/OneJev1.6-4B` | `tpu-v7x` | `flide-torchtpu` | `W1-inline-triage` | 5 | 58.1 ms | 188.0 ms | **3.24x** | 3.46x | 93.6% |
| `OmniJev/OneJev1.6-4B` | `tpu-v7x` | `flide-torchtpu` | `W2-policy-audit` | 15 | 168.5 ms | 1921.5 ms | **11.40x** | 10.53x | 108.3% |
| `OmniJev/OneJev1.6-4B` | `tpu-v7x` | `flide-torchtpu` | `W3-long-doc-eval` | 20 | 463.7 ms | 7545.8 ms | **16.27x** | 17.43x | 93.3% |
| `Qwen/Qwen3.5-27B` | `nvidia-b200` | `flide` | `W1-inline-triage` | 5 | 77.1 ms | 312.4 ms | **4.05x** | 3.46x | 117.0% |
| `Qwen/Qwen3.5-27B` | `nvidia-b200` | `flide` | `W2-policy-audit` | 15 | 244.4 ms | 2976.1 ms | **12.18x** | 10.53x | 115.6% |
| `Qwen/Qwen3.5-27B` | `nvidia-b200` | `flide` | `W3-long-doc-eval` | 20 | 874.1 ms | 15955.1 ms | **18.25x** | 17.43x | 104.7% |
| `Qwen/Qwen3.5-27B` | `nvidia-b200` | `vllm` | `W1-inline-triage` | 5 | 104.7 ms | 131.8 ms | **1.26x** | 3.46x | 36.4% |
| `Qwen/Qwen3.5-27B` | `nvidia-b200` | `vllm` | `W2-policy-audit` | 15 | 458.4 ms | 647.0 ms | **1.41x** | 10.53x | 13.4% |
| `Qwen/Qwen3.5-27B` | `nvidia-b200` | `vllm` | `W3-long-doc-eval` | 20 | 1200.0 ms | 1358.4 ms | **1.13x** | 17.43x | 6.5% |
| `Qwen/Qwen3.5-27B` | `tpu-v7x` | `flide-torchtpu` | `W1-inline-triage` | 5 | 273.9 ms | 824.9 ms | **3.01x** | 3.46x | 87.0% |
| `Qwen/Qwen3.5-27B` | `tpu-v7x` | `flide-torchtpu` | `W2-policy-audit` | 15 | 781.5 ms | 9597.2 ms | **12.28x** | 10.53x | 116.6% |
| `Qwen/Qwen3.5-27B` | `tpu-v7x` | `flide-torchtpu` | `W3-long-doc-eval` | 20 | 1973.5 ms | 35496.6 ms | **17.99x** | 17.43x | 103.2% |
| `Qwen/Qwen3.5-27B` | `tpu-v7x` | `vllm-torchtpu` | `W1-inline-triage` | 5 | 77.7 ms | 128.0 ms | **1.65x** | 3.46x | 47.6% |
| `Qwen/Qwen3.5-27B` | `tpu-v7x` | `vllm-torchtpu` | `W2-policy-audit` | 15 | 310.0 ms | 946.6 ms | **3.05x** | 10.53x | 29.0% |
| `Qwen/Qwen3.5-27B` | `tpu-v7x` | `vllm-torchtpu` | `W3-long-doc-eval` | 20 | 671.5 ms | 1275.8 ms | **1.90x** | 17.43x | 10.9% |
| `jaredpalmer/kev-27b` | `nvidia-b200` | `flide` | `W1-inline-triage` | 5 | 77.8 ms | 310.2 ms | **3.98x** | 3.46x | 115.1% |
| `jaredpalmer/kev-27b` | `nvidia-b200` | `flide` | `W2-policy-audit` | 15 | 231.6 ms | 2977.4 ms | **12.85x** | 10.53x | 122.0% |
| `jaredpalmer/kev-27b` | `nvidia-b200` | `flide` | `W3-long-doc-eval` | 20 | 858.0 ms | 16095.6 ms | **18.76x** | 17.43x | 107.6% |
| `jaredpalmer/kev-27b` | `tpu-v7x` | `flide-torchtpu` | `W1-inline-triage` | 5 | 275.8 ms | 823.6 ms | **2.99x** | 3.46x | 86.3% |
| `jaredpalmer/kev-27b` | `tpu-v7x` | `flide-torchtpu` | `W2-policy-audit` | 15 | 783.4 ms | 9645.6 ms | **12.31x** | 10.53x | 116.9% |
| `jaredpalmer/kev-27b` | `tpu-v7x` | `flide-torchtpu` | `W3-long-doc-eval` | 20 | 1980.1 ms | 35833.3 ms | **18.10x** | 17.43x | 103.8% |
