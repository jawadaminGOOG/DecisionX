# DecisionX Companion Calibration & Exactness Table

| Model | Precision | Accelerator | Engine | Worst Max / Mean TVD | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | 0.00619 / 0.00106 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06325 | 0.0819 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | 0.01230 / 0.00132 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06323 | 0.0700 | 0.00% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | 0.00855 / 0.00112 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 91.0% | 0.06325 | 0.0817 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | 0.01880 / 0.00228 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01486 | 0.0537 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | 0.01416 / 0.00237 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01477 | 0.0539 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | 0.01446 / 0.00196 (PASS) | `hotchpotch/S1MB-english-v1` (100) | 99.0% | 0.01487 | 0.0543 | 0.00% |

> **Brier formula:** `symmetric_0_1` (`0.5 * sum_k (p_k - y_k)^2`, bounded in `[0, 1]`).

## State-Forking Efficiency (Bundled vs. Sum of Isolated `Q=1` Calls)

| Model | Precision | Accelerator | Engine | TP×DP | Workload | Q | Bundled Mean | Isolated Sum | Measured Speedup | Cold Isolated Sum | Cold Speedup | Theoretical Token Reduction | Forking Efficiency |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 69.7 ms | 252.1 ms | **3.62x** | 259.9 ms | **3.73x** | 3.93x | 94.8% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 216.8 ms | 2652.5 ms | **12.24x** | 2703.7 ms | **12.47x** | 11.87x | 105.1% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 842.6 ms | 14816.6 ms | **17.58x** | 15110.8 ms | **17.93x** | 18.30x | 98.0% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=1×DP=1` | `W1-inline-triage` | 5 | 261.8 ms | 1025.3 ms | **3.92x** | 1031.9 ms | **3.94x** | 3.93x | 100.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=1×DP=1` | `W2-policy-audit` | 15 | 952.8 ms | 11062.0 ms | **11.61x** | 11015.0 ms | **11.56x** | 11.87x | 97.4% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=1×DP=1` | `W3-long-doc-eval` | 20 | 3382.3 ms | 60769.3 ms | **17.97x** | 60936.0 ms | **18.02x** | 18.30x | 98.5% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=1×DP=4` | `W1-inline-triage` | 5 | 171.7 ms | 569.4 ms | **3.31x** | 578.9 ms | **3.37x** | 3.93x | 85.7% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=1×DP=4` | `W2-policy-audit` | 15 | 574.5 ms | 7178.3 ms | **12.49x** | 7231.3 ms | **12.59x** | 11.87x | 106.1% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=1×DP=4` | `W3-long-doc-eval` | 20 | 1508.1 ms | 26598.5 ms | **17.64x** | 26833.6 ms | **17.79x** | 18.30x | 97.2% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 70.5 ms | 238.1 ms | **3.38x** | 246.6 ms | **3.50x** | 3.93x | 88.9% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 213.7 ms | 2590.8 ms | **12.12x** | 2646.0 ms | **12.38x** | 11.87x | 104.4% |
| `OmniJev/OneJev1.6-4B` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 572.5 ms | 9823.0 ms | **17.16x** | 10057.5 ms | **17.57x** | 18.30x | 96.0% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=2×DP=1` | `W1-inline-triage` | 5 | 193.3 ms | 781.9 ms | **4.05x** | 779.7 ms | **4.03x** | 4.19x | 96.2% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=2×DP=1` | `W2-policy-audit` | 15 | 622.6 ms | 8221.6 ms | **13.21x** | 8222.8 ms | **13.21x** | 12.86x | 102.7% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=2×DP=1` | `W3-long-doc-eval` | 20 | 2336.1 ms | 43879.7 ms | **18.78x** | 43897.8 ms | **18.79x** | 18.95x | 99.2% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 130.2 ms | 515.6 ms | **3.96x** | 512.5 ms | **3.94x** | 4.19x | 93.9% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 380.3 ms | 5027.9 ms | **13.22x** | 5020.3 ms | **13.20x** | 12.86x | 102.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-a100-40gb` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 1421.6 ms | 26242.8 ms | **18.46x** | 26244.4 ms | **18.46x** | 18.95x | 97.4% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=4×DP=1` | `W1-inline-triage` | 5 | 830.0 ms | 3501.6 ms | **4.22x** | 3500.5 ms | **4.22x** | 4.19x | 100.6% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=4×DP=1` | `W2-policy-audit` | 15 | 2864.4 ms | 38057.4 ms | **13.29x** | 38071.2 ms | **13.29x** | 12.86x | 103.3% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-l4` | `flide 0.2.3` | `TP=4×DP=1` | `W3-long-doc-eval` | 20 | 10320.1 ms | 195214.1 ms | **18.92x** | 195223.3 ms | **18.92x** | 18.95x | 99.8% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=8×DP=1` | `W1-inline-triage` | 5 | 186.4 ms | 744.7 ms | **4.00x** | 746.5 ms | **4.00x** | 4.19x | 95.5% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=8×DP=1` | `W2-policy-audit` | 15 | 674.9 ms | 9140.7 ms | **13.54x** | 9143.4 ms | **13.55x** | 12.86x | 105.3% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v5e` | `flide-torchtpu 0.3.0` | `TP=8×DP=1` | `W3-long-doc-eval` | 20 | 1710.7 ms | 32021.8 ms | **18.72x** | 32021.0 ms | **18.72x** | 18.95x | 98.8% |
