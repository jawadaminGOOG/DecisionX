# DecisionX Companion Calibration & Exactness Table

| Model | Precision | Accelerator | Engine | Max / Mean TVD | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |
| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `OmniJev/OneJev1.6-4B` | `bf16` | `nvidia-b200` | `flide 0.1.21` | 0.00678 / 0.00155 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00117 | 0.0292 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `nvidia-b200` | `flide 0.1.21` | 0.00718 / 0.00125 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0096 | 0.00% |
| `jaredpalmer/kev-27b` | `bf16` | `tpu-v7x` | `torchtpu-systemone nightly-20261124` | 0.01330 / 0.00216 (PASS) | `builtin-triage-10` (10) | 100.0% | 0.00014 | 0.0096 | 0.00% |
