# UFR-002 CPU / GPU Computational Ledger

- **Hardware**: Local CPU (16 logical cores), Python `3.13.2`, PyTorch `2.12.1+cpu`.
- **GPU Usage**: `0.0 GPU-h`. **Paid API Usage**: `0` calls / `\$0.00`.
- **New Neural Gradient Steps**: **`0 / 0`** (`G-MIXDOG-03` locked at `PENDING_USER_APPROVAL`).

| Activity | Seeds | Wall Time (s) | Measured CPU (s / CPU-h) | Gradient Steps | Outcome |
| --- | --- | --- | --- | --- | --- |
| Pytest unit/P0/ledger/G3-contract (initial debug runs ×2 + final passing run) | `997901–997911`, `998025` | `10.87` | `~12.0s` (`0.0033 CPU-h`) | `0` | Final `7/7 PASSED` |
| `run_g_mixdog_03.py --mode check-lock` & `--mode dry-run-contract` | `998025` | `~1.8` | `~2.0s` (`0.0006 CPU-h`) | `0` | `LOCK_VERIFIED`, `G03_DRY_RUN_CONTRACT_OK` |
| Preregistered 5-Study Non-Gradient Suite (`run_ufr002_nongrad_suite.py`) | `997001–997424` | `3.24` | `3.58s` (`0.000994 CPU-h`) | `0` | `11/12 SUPPORTED`, `U2-H11 NOT_SUPPORTED` |
| Post-Hoc Adversarial Diagnostics `D1–D5` (`run_ufr002_adversarial_diagnostics.py`) | `997501–997524` | `1.97` | `~2.2s` (`0.00061 CPU-h`) | `0` | Complete (`UFR002_ADVERSARIAL_DIAGNOSTICS.json`) |
| **Total UFR-002 Non-Gradient Phase** | `997001–997524`, `997901–997911` | `~17.9s` | **`~0.0055 CPU-h`** | **`0`** | Verified & within non-gradient scope |
