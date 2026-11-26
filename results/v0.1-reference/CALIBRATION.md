# DecisionX Companion Calibration & Exactness Table

| Model | Precision | Accelerator | Engine | Max TVD (Gate < 0.01) | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide` | 0.00678 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00117 | 0.0292 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide` | 0.00718 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0096 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `torchtpu-systemone` | 0.00820 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00015 | 0.0097 | 0.00% |
