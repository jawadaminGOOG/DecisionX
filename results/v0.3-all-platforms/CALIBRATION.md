# DecisionX Companion Calibration & Exactness Table

| Model | Precision | Accelerator | Engine | Worst Max / Mean TVD | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | 0.00619 / 0.00106 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06325 | 0.0819 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | 0.00850 / 0.00166 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00117 | 0.0292 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | 0.01195 / 0.00106 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06296 | 0.0759 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | 0.01230 / 0.00132 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06323 | 0.0700 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | 0.01197 / 0.00125 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06294 | 0.0697 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | 0.00855 / 0.00112 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06325 | 0.0817 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-config-stageA` | 0.02240 / 0.00273 (FAIL) | `hotchpotch/S1MB-english-v1` (100) | 89.0% | 0.09007 | 0.0724 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | 0.01151 / 0.00217 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 89.0% | 0.08993 | 0.0799 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | 0.00878 / 0.00146 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06327 | 0.0701 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | 0.01504 / 0.00249 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 89.0% | 0.08976 | 0.0794 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | 0.01362 / 0.00241 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 89.0% | 0.08973 | 0.0797 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | 0.00792 / 0.00154 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00120 | 0.0294 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `nvidia-b200` | `flide 0.1.22` | 0.03211 / 0.00707 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00148 | 0.0314 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `tpu-v7x` | `flide-torchtpu 0.1.0` | 0.02772 / 0.00670 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00122 | 0.0293 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | 0.02347 / 0.00302 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0031 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `vllm 0.34.0` | 0.03796 / 0.00401 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0029 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | 0.03837 / 0.00622 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0029 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | 0.03965 / 0.00650 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0029 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | 0.03769 / 0.00608 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0031 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | 0.04165 / 0.00287 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0030 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-config-stageA` | 0.05875 / 0.00702 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0030 | 0.00% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-fork-stageB` | 0.06742 / 0.00706 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00001 | 0.0030 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | 0.01880 / 0.00228 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01486 | 0.0537 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | 0.01277 / 0.00248 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0096 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | 0.00923 / 0.00158 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01511 | 0.0542 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | 0.01416 / 0.00237 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01477 | 0.0539 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | 0.01533 / 0.00166 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01478 | 0.0537 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | 0.01446 / 0.00196 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01487 | 0.0543 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | 0.01676 / 0.00217 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01493 | 0.0542 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | 0.01244 / 0.00160 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0095 | 0.00% |
| `jaredpalmer/kev-27b` | `fp8` | `nvidia-b200` | `flide 0.1.22` | 0.04013 / 0.00622 (FAIL) | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0094 | 0.00% |

> **Brier formula:** `symmetric_0_1` (`0.5 * sum_k (p_k - y_k)^2`, bounded in `[0, 1]`), `legacy_v01` (v0.1 unhalved multi-class `[0, 2]` — not directly comparable to `symmetric_0_1`).

## State-Forking Efficiency (Bundled vs. Sum of Isolated `Q=1` Calls)

| Model | Precision | Accelerator | Engine | TP×DP | Workload | Q | Bundled Mean | Isolated Sum | Measured Speedup | Cold Isolated Sum | Cold Speedup | Theoretical Token Reduction | Forking Efficiency |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 69.7 ms | 252.1 ms | **3.62x** | 259.9 ms | **3.73x** | 3.93x | 94.8% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 216.8 ms | 2652.5 ms | **12.24x** | 2703.7 ms | **12.47x** | 11.87x | 105.1% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 842.6 ms | 14816.6 ms | **17.58x** | 15110.8 ms | **17.93x** | 18.30x | 98.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 20.6 ms | 79.7 ms | **3.88x** | — | — | 3.46x | 112.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 63.9 ms | 742.0 ms | **11.62x** | — | — | 10.53x | 110.3% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 194.8 ms | 3205.1 ms | **16.45x** | — | — | 17.43x | 94.4% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 24.8 ms | 94.4 ms | **3.80x** | 99.5 ms | **4.00x** | 3.93x | 96.7% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 80.4 ms | 930.9 ms | **11.58x** | 958.4 ms | **11.92x** | 11.87x | 97.6% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 284.1 ms | 4883.4 ms | **17.19x** | 4997.5 ms | **17.59x** | 18.30x | 94.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 261.8 ms | 1025.3 ms | **3.92x** | 1031.9 ms | **3.94x** | 3.93x | 100.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 952.8 ms | 11062.0 ms | **11.61x** | 11015.0 ms | **11.56x** | 11.87x | 97.4% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 3382.3 ms | 60769.3 ms | **17.97x** | 60936.0 ms | **18.02x** | 18.30x | 98.5% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 42.3 ms | 165.8 ms | **3.92x** | 169.8 ms | **4.02x** | 3.93x | 99.8% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 137.1 ms | 1630.8 ms | **11.89x** | 1658.4 ms | **12.09x** | 11.87x | 100.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 510.5 ms | 9108.0 ms | **17.84x** | 9218.5 ms | **18.06x** | 18.30x | 97.5% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=1×DP=4` | `W1-inline-triage` | 5 | 171.7 ms | 569.4 ms | **3.31x** | 578.9 ms | **3.37x** | 3.93x | 85.7% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=1×DP=4` | `W2-policy-audit` | 15 | 574.5 ms | 7178.3 ms | **12.49x** | 7231.3 ms | **12.59x** | 11.87x | 106.1% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=1×DP=4` | `W3-long-doc-eval` | 20 | 1508.1 ms | 26598.5 ms | **17.64x** | 26833.6 ms | **17.79x** | 18.30x | 97.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 70.5 ms | 238.1 ms | **3.38x** | 246.6 ms | **3.50x** | 3.93x | 88.9% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 213.7 ms | 2590.8 ms | **12.12x** | 2646.0 ms | **12.38x** | 11.87x | 104.4% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 572.5 ms | 9823.0 ms | **17.16x** | 10057.5 ms | **17.57x** | 18.30x | 96.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 147.0 ms | 114.1 ms | **0.78x** | 264.3 ms | **1.80x** | 3.74x | 48.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 384.1 ms | 447.9 ms | **1.17x** | 2073.2 ms | **5.40x** | 10.53x | 51.3% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1539.5 ms | 1198.8 ms | **0.78x** | 12160.0 ms | **7.90x** | 17.43x | 45.3% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 90.3 ms | 321.6 ms | **3.56x** | 320.4 ms | **3.55x** | 3.74x | 94.7% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 361.1 ms | 1926.6 ms | **5.34x** | 1970.7 ms | **5.46x** | 10.53x | 51.8% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1298.1 ms | 8983.8 ms | **6.92x** | 8968.2 ms | **6.91x** | 17.43x | 39.6% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=1×DP=4` | `W1-inline-triage` | 5 | 81.9 ms | 215.8 ms | **2.64x** | 222.3 ms | **2.72x** | 3.93x | 67.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=1×DP=4` | `W2-policy-audit` | 15 | 233.1 ms | 2496.9 ms | **10.71x** | 2534.9 ms | **10.88x** | 11.87x | 90.3% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=1×DP=4` | `W3-long-doc-eval` | 20 | 608.1 ms | 9678.1 ms | **15.92x** | 9824.3 ms | **16.16x** | 18.30x | 87.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 36.3 ms | 109.8 ms | **3.02x** | 119.8 ms | **3.30x** | 3.93x | 76.9% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 102.2 ms | 1117.2 ms | **10.94x** | 1180.7 ms | **11.56x** | 11.87x | 92.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 268.1 ms | 4176.2 ms | **15.58x** | 4379.0 ms | **16.34x** | 18.30x | 85.1% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 90.5 ms | 88.0 ms | **0.97x** | 136.0 ms | **1.50x** | 3.94x | 38.1% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 269.7 ms | 304.7 ms | **1.13x** | 1378.5 ms | **5.11x** | 12.07x | 42.4% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 774.4 ms | 868.3 ms | **1.12x** | 5131.4 ms | **6.63x** | 18.47x | 35.9% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 59.0 ms | 216.7 ms | **3.67x** | 216.1 ms | **3.66x** | 3.94x | 92.8% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 216.0 ms | 1537.1 ms | **7.12x** | 1542.8 ms | **7.14x** | 12.07x | 59.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 826.7 ms | 5279.1 ms | **6.39x** | 5265.7 ms | **6.37x** | 18.47x | 34.5% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W1-inline-triage` | 5 | 58.1 ms | 188.0 ms | **3.24x** | — | — | 3.46x | 93.6% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W2-policy-audit` | 15 | 168.5 ms | 1921.5 ms | **11.40x** | — | — | 10.53x | 108.3% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W3-long-doc-eval` | 20 | 463.7 ms | 7545.8 ms | **16.27x** | — | — | 17.43x | 93.3% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 40.4 ms | 132.6 ms | **3.28x** | — | — | 3.46x | 94.8% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 108.5 ms | 1193.6 ms | **11.00x** | — | — | 10.53x | 104.4% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 280.6 ms | 4309.9 ms | **15.36x** | — | — | 17.43x | 88.1% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 19.8 ms | 77.9 ms | **3.93x** | — | — | 3.46x | 113.6% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 60.1 ms | 688.5 ms | **11.45x** | — | — | 10.53x | 108.7% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 182.2 ms | 2952.3 ms | **16.20x** | — | — | 17.43x | 93.0% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W1-inline-triage` | 5 | 57.5 ms | 180.0 ms | **3.13x** | — | — | 3.46x | 90.5% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W2-policy-audit` | 15 | 150.5 ms | 1638.3 ms | **10.89x** | — | — | 10.53x | 103.4% |
| `OmniJev/OneJev1.6-4B` | `fp8` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W3-long-doc-eval` | 20 | 410.8 ms | 6501.1 ms | **15.83x** | — | — | 17.43x | 90.8% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 77.1 ms | 312.4 ms | **4.05x** | — | — | 3.46x | 117.0% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 244.4 ms | 2976.1 ms | **12.18x** | — | — | 10.53x | 115.6% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 874.1 ms | 15955.1 ms | **18.25x** | — | — | 17.43x | 104.7% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `vllm 0.34.0` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 104.7 ms | 131.8 ms | **1.26x** | — | — | 3.46x | 36.4% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `vllm 0.34.0` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 458.4 ms | 647.0 ms | **1.41x** | — | — | 10.53x | 13.4% |
| `Qwen/Qwen3.5-27B` | `bf16` | `nvidia-b200` | `vllm 0.34.0` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 1200.0 ms | 1358.4 ms | **1.13x** | — | — | 17.43x | 6.5% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=8×DP=1` | `W1-inline-triage` | 5 | 195.0 ms | 782.1 ms | **4.01x** | 783.4 ms | **4.02x** | 3.74x | 107.3% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=8×DP=1` | `W2-policy-audit` | 15 | 796.4 ms | 5593.7 ms | **7.02x** | 5793.4 ms | **7.28x** | 10.53x | 69.1% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v5e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=8×DP=1` | `W3-long-doc-eval` | 20 | 2348.7 ms | 25890.0 ms | **11.02x** | 25890.4 ms | **11.02x** | 17.43x | 63.2% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 204.9 ms | 170.1 ms | **0.83x** | 435.0 ms | **2.12x** | 3.94x | 53.8% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 649.9 ms | 580.3 ms | **0.89x** | 5367.1 ms | **8.26x** | 12.07x | 68.4% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 2458.1 ms | 1311.2 ms | **0.53x** | 19949.0 ms | **8.12x** | 18.47x | 43.9% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 131.2 ms | 535.8 ms | **4.08x** | 536.0 ms | **4.08x** | 3.94x | 103.6% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 479.7 ms | 5310.4 ms | **11.07x** | 5304.6 ms | **11.06x** | 12.07x | 91.6% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v6e` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1528.8 ms | 18423.4 ms | **12.05x** | 18421.2 ms | **12.05x** | 18.47x | 65.2% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W1-inline-triage` | 5 | 273.9 ms | 824.9 ms | **3.01x** | — | — | 3.46x | 87.0% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W2-policy-audit` | 15 | 781.5 ms | 9597.2 ms | **12.28x** | — | — | 10.53x | 116.6% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W3-long-doc-eval` | 20 | 1973.5 ms | 35496.6 ms | **17.99x** | — | — | 17.43x | 103.2% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 200.2 ms | 170.0 ms | **0.85x** | 450.2 ms | **2.25x** | 1.00x | 84.9% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 945.3 ms | 670.9 ms | **0.71x** | 3663.1 ms | **3.88x** | 1.00x | 71.0% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-config-stageA` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 1952.5 ms | 1328.2 ms | **0.68x** | 18602.5 ms | **9.53x** | 1.00x | 68.0% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=1×DP=2` | `W1-inline-triage` | 5 | 313.0 ms | 882.8 ms | **2.82x** | 882.9 ms | **2.82x** | 1.00x | 282.1% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=1×DP=2` | `W2-policy-audit` | 15 | 886.4 ms | 6081.9 ms | **6.86x** | 6842.4 ms | **7.72x** | 1.00x | 686.2% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=1×DP=2` | `W3-long-doc-eval` | 20 | 2437.8 ms | 29517.9 ms | **12.11x** | 29502.6 ms | **12.10x** | 1.00x | 1210.8% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 159.7 ms | 557.3 ms | **3.49x** | 555.7 ms | **3.48x** | 1.00x | 349.0% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 522.3 ms | 3624.8 ms | **6.94x** | 4059.1 ms | **7.77x** | 1.00x | 694.0% |
| `Qwen/Qwen3.5-27B` | `bf16` | `tpu-v7x` | `vllm-torchtpu 0.34.0-fork-stageB` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 1563.2 ms | 16607.7 ms | **10.62x** | 16591.2 ms | **10.61x** | 1.00x | 1062.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 193.3 ms | 781.9 ms | **4.05x** | 779.7 ms | **4.03x** | 4.19x | 96.2% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 622.6 ms | 8221.6 ms | **13.21x** | 8222.8 ms | **13.21x** | 12.86x | 102.7% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 2336.1 ms | 43879.7 ms | **18.78x** | 43897.8 ms | **18.79x** | 18.95x | 99.2% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 130.2 ms | 515.6 ms | **3.96x** | 512.5 ms | **3.94x** | 4.19x | 93.9% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 380.3 ms | 5027.9 ms | **13.22x** | 5020.3 ms | **13.20x** | 12.86x | 102.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1421.6 ms | 26242.8 ms | **18.46x** | 26244.4 ms | **18.46x** | 18.95x | 97.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 77.8 ms | 310.2 ms | **3.98x** | — | — | 3.46x | 115.1% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 231.6 ms | 2977.4 ms | **12.85x** | — | — | 10.53x | 122.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 858.0 ms | 16095.6 ms | **18.76x** | — | — | 17.43x | 107.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 51.7 ms | 213.9 ms | **4.14x** | — | — | 3.46x | 119.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 161.1 ms | 2070.2 ms | **12.85x** | — | — | 10.53x | 122.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 519.1 ms | 9564.2 ms | **18.43x** | — | — | 17.43x | 105.7% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 44.4 ms | 177.0 ms | **3.99x** | — | — | 3.46x | 115.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 113.3 ms | 1514.6 ms | **13.37x** | — | — | 10.53x | 126.9% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.22` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 349.3 ms | 6166.0 ms | **17.65x** | — | — | 17.43x | 101.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 126.2 ms | 509.7 ms | **4.04x** | 516.2 ms | **4.09x** | 4.19x | 96.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 394.8 ms | 5046.0 ms | **12.78x** | 5084.4 ms | **12.88x** | 12.86x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 1474.6 ms | 27765.7 ms | **18.83x** | 27976.2 ms | **18.97x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 126.2 ms | 509.7 ms | **4.04x** | 516.2 ms | **4.09x** | 4.19x | 96.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 394.8 ms | 5046.0 ms | **12.78x** | 5084.4 ms | **12.88x** | 12.86x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 1474.6 ms | 27765.7 ms | **18.83x** | 27976.2 ms | **18.97x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 126.2 ms | 509.7 ms | **4.04x** | 516.2 ms | **4.09x** | 4.19x | 96.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 394.8 ms | 5046.0 ms | **12.78x** | 5084.4 ms | **12.88x** | 12.86x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1474.6 ms | 27765.7 ms | **18.83x** | 27976.2 ms | **18.97x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 830.0 ms | 3501.6 ms | **4.22x** | 3500.5 ms | **4.22x** | 4.19x | 100.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 2864.4 ms | 38057.4 ms | **13.29x** | 38071.2 ms | **13.29x** | 12.86x | 103.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 10320.1 ms | 195214.1 ms | **18.92x** | 195223.3 ms | **18.92x** | 18.95x | 99.8% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 205.7 ms | 859.1 ms | **4.18x** | 857.6 ms | **4.17x** | 4.19x | 99.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 718.8 ms | 9152.1 ms | **12.73x** | 9155.2 ms | **12.74x** | 12.86x | 99.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 2679.5 ms | 50466.1 ms | **18.83x** | 50455.3 ms | **18.83x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 205.7 ms | 859.1 ms | **4.18x** | 857.6 ms | **4.17x** | 4.19x | 99.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 718.8 ms | 9152.1 ms | **12.73x** | 9155.2 ms | **12.74x** | 12.86x | 99.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 2679.5 ms | 50466.1 ms | **18.83x** | 50455.3 ms | **18.83x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 205.7 ms | 859.1 ms | **4.18x** | 857.6 ms | **4.17x** | 4.19x | 99.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 718.8 ms | 9152.1 ms | **12.73x** | 9155.2 ms | **12.74x** | 12.86x | 99.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 2679.5 ms | 50466.1 ms | **18.83x** | 50455.3 ms | **18.83x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=8×DP=1` | `W1-inline-triage` | 5 | 186.4 ms | 744.7 ms | **4.00x** | 746.5 ms | **4.00x** | 4.19x | 95.5% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=8×DP=1` | `W2-policy-audit` | 15 | 674.9 ms | 9140.7 ms | **13.54x** | 9143.4 ms | **13.55x** | 12.86x | 105.3% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=8×DP=1` | `W3-long-doc-eval` | 20 | 1710.7 ms | 32021.8 ms | **18.72x** | 32021.0 ms | **18.72x** | 18.95x | 98.8% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 119.0 ms | 426.7 ms | **3.58x** | 426.5 ms | **3.58x** | 4.19x | 85.5% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 391.1 ms | 5022.2 ms | **12.84x** | 5021.4 ms | **12.84x** | 12.86x | 99.8% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1013.1 ms | 18040.0 ms | **17.81x** | 18035.2 ms | **17.80x** | 18.95x | 94.0% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W1-inline-triage` | 5 | 275.8 ms | 823.6 ms | **2.99x** | — | — | 3.46x | 86.3% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W2-policy-audit` | 15 | 783.4 ms | 9645.6 ms | **12.31x** | — | — | 10.53x | 116.9% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=1×DP=8` | `W3-long-doc-eval` | 20 | 1980.1 ms | 35833.3 ms | **18.10x** | — | — | 17.43x | 103.8% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 136.2 ms | 524.2 ms | **3.85x** | — | — | 3.46x | 111.2% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 416.3 ms | 5407.8 ms | **12.99x** | — | — | 10.53x | 123.3% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 1088.0 ms | 19938.9 ms | **18.33x** | — | — | 17.43x | 105.1% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 121.4 ms | 511.7 ms | **4.21x** | — | — | 3.46x | 121.7% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 410.6 ms | 5555.9 ms | **13.53x** | — | — | 10.53x | 128.5% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `flide-torchtpu 0.1.0` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1022.6 ms | 18987.2 ms | **18.57x** | — | — | 17.43x | 106.5% |
| `jaredpalmer/kev-27b` | `fp8` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 59.5 ms | 249.3 ms | **4.19x** | — | — | 3.46x | 121.0% |
| `jaredpalmer/kev-27b` | `fp8` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 196.3 ms | 2460.4 ms | **12.53x** | — | — | 10.53x | 119.0% |
| `jaredpalmer/kev-27b` | `fp8` | `nvidia-b200` | `flide 0.1.22` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 739.3 ms | 13815.4 ms | **18.69x** | — | — | 17.43x | 107.2% |
