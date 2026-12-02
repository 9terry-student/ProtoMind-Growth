# UFR-002 CPU / GPU Computational Ledger

- **Hardware**: Local CPU (16 logical cores; `torch.set_num_threads(1)` enforced during `G-MIXDOG-03`), Python `3.13.2`, PyTorch `2.12.1+cpu`.
- **GPU Usage**: `0.0 GPU-h`. **Paid API Usage**: `0` calls / `\$0.00`.
- **Approved `G-MIXDOG-03` Neural Gradient Steps**: **`175,200 / 182,400`** (`COMPLETED_DO_NOT_EXECUTE` permanently locked; `0` additional steps post-completion).

| Activity | Seeds | Wall Time (s) | Measured CPU (s / CPU-h) | Gradient Steps | Outcome |
| --- | --- | --- | --- | --- | --- |
| Pytest unit/P0/ledger/G3-contract (initial debug runs ×2 + final passing run) | `997901–997911`, `998025` | `10.87` | `~12.0s` (`0.0033 CPU-h`) | `0` | Final `7/7 PASSED` |
| `run_g_mixdog_03.py --mode check-lock` & `--mode dry-run-contract` | `998025` | `~1.8` | `~2.0s` (`0.0006 CPU-h`) | `0` | `LOCK_VERIFIED`, `G03_DRY_RUN_CONTRACT_OK` |
| Preregistered 5-Study Non-Gradient Suite (`run_ufr002_nongrad_suite.py`) | `997001–997424` | `3.24` | `3.58s` (`0.000994 CPU-h`) | `0` | `11/12 SUPPORTED`, `U2-H11 NOT_SUPPORTED` |
| Post-Hoc Adversarial Diagnostics `D1–D5` (`run_ufr002_adversarial_diagnostics.py`) | `997501–997524` | `1.97` | `~2.2s` (`0.00061 CPU-h`) | `0` | Complete (`UFR002_ADVERSARIAL_DIAGNOSTICS.json`) |
| **Subtotal UFR-002 Non-Gradient Phase** | `997001–997524`, `997901–997911` | `~17.9s` | **`~0.0055 CPU-h`** | **`0`** | Verified & approved (Round 2 `PASS`) |
| `G-MIXDOG-03` Non-Reporting Smoke (`--mode smoke`, `torch.set_num_threads(1)`) | `998025` | `6.70` | `6.39s` (`0.001775 CPU-h`) | `2,400` | `G03_SMOKE_COMPLETE`, ckpt `367,059` B verified |
| `G-MIXDOG-03` DEV 24 Roots (`--mode dev24`, `torch.set_num_threads(1)`) | `998001–998024` | `357.85` | `355.77s` (`0.098824 CPU-h`, incl. `0.000013` precompute) | `172,800` | `G03_DEV24_COMPLETE` (`H1/H5/H6 SUPPORTED`, `H2/H3 NOT_SUPPORTED`, `H4 DESCRIPTIVE`) |
| **Subtotal `G-MIXDOG-03` Gradient Phase (Ledger-Verified)** | `998001–998025` | `364.55` | **`0.100599 / 0.90 CPU-h`** (`0.100586` lease + `0.000013` precompute) | **`175,200 / 182,400`** | `0` OPEN/ABORT/CRASH; Post-Audit **`PASS`**; Locked `COMPLETED_DO_NOT_EXECUTE` |
| **Grand Total UFR-002** | `997001–998025` | `~382.5s` | **`~0.1061 CPU-h`** | **`175,200`** | Within authorized budget; `0` GPU-h / `\$0.00` |
