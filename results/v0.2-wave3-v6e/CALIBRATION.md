# DecisionX Companion Calibration & Exactness Table

| Model | Precision | Accelerator | Engine | Worst Max / Mean TVD | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | 0.01195 / 0.00106 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06296 | 0.0759 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | 0.01197 / 0.00125 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06294 | 0.0697 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | 0.00878 / 0.00146 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06327 | 0.0701 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | 0.00923 / 0.00158 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01511 | 0.0542 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | 0.01533 / 0.00166 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01478 | 0.0537 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | 0.01676 / 0.00217 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01493 | 0.0542 | 0.00% |

> **Brier formula:** `symmetric_0_1` (`0.5 * sum_k (p_k - y_k)^2`, bounded in `[0, 1]`).

## State-Forking Efficiency (Bundled vs. Sum of Isolated `Q=1` Calls)

| Model | Precision | Accelerator | Engine | TP×DP | Workload | Q | Bundled Mean | Isolated Sum | Measured Speedup | Cold Isolated Sum | Cold Speedup | Theoretical Token Reduction | Forking Efficiency |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 24.8 ms | 94.4 ms | **3.80x** | 99.5 ms | **4.00x** | 3.93x | 96.7% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 80.4 ms | 930.9 ms | **11.58x** | 958.4 ms | **11.92x** | 11.87x | 97.6% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 284.1 ms | 4883.4 ms | **17.19x** | 4997.5 ms | **17.59x** | 18.30x | 94.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 42.3 ms | 165.8 ms | **3.92x** | 169.8 ms | **4.02x** | 3.93x | 99.8% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 137.1 ms | 1630.8 ms | **11.89x** | 1658.4 ms | **12.09x** | 11.87x | 100.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 510.5 ms | 9108.0 ms | **17.84x** | 9218.5 ms | **18.06x** | 18.30x | 97.5% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=1×DP=4` | `W1-inline-triage` | 5 | 81.9 ms | 215.8 ms | **2.64x** | 222.3 ms | **2.72x** | 3.93x | 67.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=1×DP=4` | `W2-policy-audit` | 15 | 233.1 ms | 2496.9 ms | **10.71x** | 2534.9 ms | **10.88x** | 11.87x | 90.3% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=1×DP=4` | `W3-long-doc-eval` | 20 | 608.1 ms | 9678.1 ms | **15.92x** | 9824.3 ms | **16.16x** | 18.30x | 87.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 36.3 ms | 109.8 ms | **3.02x** | 119.8 ms | **3.30x** | 3.93x | 76.9% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 102.2 ms | 1117.2 ms | **10.94x** | 1180.7 ms | **11.56x** | 11.87x | 92.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 268.1 ms | 4176.2 ms | **15.58x** | 4379.0 ms | **16.34x** | 18.30x | 85.1% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 126.2 ms | 509.7 ms | **4.04x** | 516.2 ms | **4.09x** | 4.19x | 96.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 394.8 ms | 5046.0 ms | **12.78x** | 5084.4 ms | **12.88x** | 12.86x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 1474.6 ms | 27765.7 ms | **18.83x** | 27976.2 ms | **18.97x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 126.2 ms | 509.7 ms | **4.04x** | 516.2 ms | **4.09x** | 4.19x | 96.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 394.8 ms | 5046.0 ms | **12.78x** | 5084.4 ms | **12.88x** | 12.86x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 1474.6 ms | 27765.7 ms | **18.83x** | 27976.2 ms | **18.97x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 126.2 ms | 509.7 ms | **4.04x** | 516.2 ms | **4.09x** | 4.19x | 96.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 394.8 ms | 5046.0 ms | **12.78x** | 5084.4 ms | **12.88x** | 12.86x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-h100` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1474.6 ms | 27765.7 ms | **18.83x** | 27976.2 ms | **18.97x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 205.7 ms | 859.1 ms | **4.18x** | 857.6 ms | **4.17x** | 4.19x | 99.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 718.8 ms | 9152.1 ms | **12.73x** | 9155.2 ms | **12.74x** | 12.86x | 99.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 2679.5 ms | 50466.1 ms | **18.83x** | 50455.3 ms | **18.83x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 205.7 ms | 859.1 ms | **4.18x** | 857.6 ms | **4.17x** | 4.19x | 99.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 718.8 ms | 9152.1 ms | **12.73x** | 9155.2 ms | **12.74x** | 12.86x | 99.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 2679.5 ms | 50466.1 ms | **18.83x** | 50455.3 ms | **18.83x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 205.7 ms | 859.1 ms | **4.18x** | 857.6 ms | **4.17x** | 4.19x | 99.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 718.8 ms | 9152.1 ms | **12.73x** | 9155.2 ms | **12.74x** | 12.86x | 99.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-rtx-pro-6000` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 2679.5 ms | 50466.1 ms | **18.83x** | 50455.3 ms | **18.83x** | 18.95x | 99.4% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 119.0 ms | 426.7 ms | **3.58x** | 426.5 ms | **3.58x** | 4.19x | 85.5% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 391.1 ms | 5022.2 ms | **12.84x** | 5021.4 ms | **12.84x** | 12.86x | 99.8% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v6e` | `flide-torchtpu 0.2.0` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1013.1 ms | 18040.0 ms | **17.81x** | 18035.2 ms | **17.80x** | 18.95x | 94.0% |
