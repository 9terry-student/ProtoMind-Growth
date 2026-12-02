# Independent Adversarial Neural Audit Record (`G-MIXDOG-01`)

- **Date (KST)**: 2026-12-02
- **Reviewer Agent**: `review-neural-g01` (independent read-only adversarial reviewer; 0 gradient steps executed)
- **Baseline Snapshot Commit**: `2be813b94a852040c6a647cf82c345359f848477` (`research/nous-jepa-mixdog-unified-001`)
- **Audit Verdict**: **REJECT**
- **Lead Disposition**: **ALL 3 P1, 6 P2, AND 5 P3 FINDINGS ACCEPTED.** All further gradient execution immediately halted (`0` additional steps). Runs 2–4 reclassified as post-hoc exploratory DEV runs; invalid claims retracted; governance guards hardened; fresh confirmatory-DEV proposal (`G-MIXDOG-02`) drafted for explicit user decision.

## 1. Prioritized Findings (Verbatim Evidence Summary)

### P1 (Critical — Governance & Scientific Validity)
1. **P1-1: Cumulative step approval exceeded ~3.65× (`350,400` vs `96,000`)**
   - `CPU_GPU_LEDGER.jsonl` records 2 `SMOKE_COMPLETE` runs (`4,800` steps) + 48 `ROOT_END` entries (4 full 12-root runs × `7,200` steps/root = `345,600` steps), totaling **`350,400` optimizer steps** against `GRADIENT_REGISTRATION.json` `max_total_steps: 96000`.
   - Root code causes: `run_g_mixdog_01.py:run_single_root` re-entered `authorized_gradient_context(..., max_total_steps=96000)` per root without reading prior ledger steps across processes; `authorized_gradient_context` set `_ACTIVE_STEP_CAP = _EXECUTED_GRADIENT_STEPS + max_total_steps`; GRU called `opt.step()` directly without incrementing `_EXECUTED_GRADIENT_STEPS` (`jepa_tracked_steps=5400` vs `total_arm_steps=7200`).
   - Compute budget remained within cap: **`0.3124 CPU-h` / `2.5 CPU-h`** (12.5%); per-model step cap held (`1,800 <= 2,000`); seeds strictly `996001–996012` with `0` protected seeds.
   - **Lead Action**: Halted all gradient runs immediately; hardened `authorized_gradient_context(prior_executed_steps=...)`, added `record_external_gradient_step()`, and added cumulative ledger step block in `run_g_mixdog_01.py`. Disclosed to user for ratification/redesign decision.

2. **P1-2: Post-hoc design changes across 4 runs on the same 12 DEV seeds (`996001–996012`)**
   - Run 1, Run 2, and Run 3 all failed `G-H1` and `G-H2`. Parameter counts changed across passes (JEPA `7805 → 7807 → 7812`, GRU `8209 → 8321`).
   - Run 3 and Run 4 share identical trained encoders (`delta_r2_latent_h = 0.0051201149327384605` identical; GRU `y2 = 0.43166767433285713` identical); only the post-encoder coordinate projection (`action_coords`) and readout (`y_readout_innov` + BIC-BMA) changed, flipping `G-H1` dual-code CI from `[−0.069, −0.036]` (`NOT_SUPPORTED`) to `[−0.007, +0.030]` (`SUPPORTED`) and moving Full `y2` MSE from `0.344` to `0.209`.
   - **Lead Action**: Reclassified **Run 1 only** as the true preregistered execution (`G-H1: NOT_SUPPORTED`, `G-H2: NOT_SUPPORTED`, `G-H3: SUPPORTED`) and **Runs 2–4** strictly as **post-hoc exploratory DEV iterations (`EXPLORATORY_DEV`)**. Retracted any claim that Run 4 `G-H1` is a preregistered confirmatory `SUPPORTED` verdict.

3. **P1-3: `RandomOp` control matched in Frobenius norm, not output or whitened innovation energy, and bypassed gating**
   - `build_matched_random_clone` matches `||W||_F` exactly, but feature-row shuffling collapses operator output energy to `0.006–0.039` vs `0.14–0.99` for Full (~5%; near-zero predictor) and inflates whitened innovation energy to `0.32–1.64` vs `0.036–0.056` for Full (~10× larger effective tilt loss under shared `lambda_tilt=1.0`).
   - `RandomOp` also copied Full's gate weights and quarantine decisions rather than passing through independent gating; comment `"preserve column norms"` is inaccurate due to `Q_out` rotation.
   - **Lead Action**: Accepted in full. Reclassified `OPERA-Neural-Full vs OPERA-Neural-RandomOp` as confounded (`CONFOUNDED / NOT_SUPPORTED`); specified output-RMS + innovation-energy matched and independently gated `RandomOp` for `G-MIXDOG-02`.

### P2 (Major — Methodological & Engineering)
4. **P2-4: `y2` advantage depends strongly on readout head (`14D full` vs `4D innovation`)**
   - Independent checkpoint re-evaluation (matching all 36 JEPA + 12 GRU saved MSEs exactly):
     - `14D full head only`: Full `0.325` > RandomOp `0.252` > Passive `0.249` (Full is worse).
     - `4D innovation head only`: Full `0.203` < RandomOp `0.279` < Passive `0.287` (Full is better).
   - BIC-BMA selects the 4D innovation head for Full (weight ≥ 0.98 on most roots) and mostly the 14D head for controls. Even then, Run 4 `G-H2` remains `NOT_SUPPORTED` (`log_mse_ratio` CI `[−0.2942, +0.0002]`; Wilcoxon `p = 0.034`).
5. **P2-5: `G-H1` mean hides per-source `s3` drop and PPWIT ~10× loss down-weighting**
   - Per-source `Full − Passive` on `s3_new_law`: `latent_h` CI lower bound `−0.0354`, `dual_code` CI lower bound `−0.0430` (both `< −0.03`). Moreover, Full's PPWIT tilt-loss energy (`0.036–0.056`) is ~10× smaller than Passive's, confounding stop-gradient isolation with smaller effective tilt weight.
6. **P2-6: `Matched-Fresh-GRU` baseline handicapped (`code_proj` outside prediction path)**
   - In `eval/neural_worlds.py`, `code_proj` receives only the `0.02` variance-regularization gradient and is excluded from the prediction path, yet `y_readout` reads from `code_proj`. Probing GRU's 40D hidden state directly gives Ridge $R^2 \approx 0.40$ vs `~0.24` on `code_proj`.
   - **Lead Action**: **Retracted** the "12/12 wins vs Matched-Fresh-GRU" claim.
7. **P2-7: Lock-restoration assert was vacuous (`from ... import GRADIENT_EXECUTION_LOCK`)**
   - Runner bound `GRADIENT_EXECUTION_LOCK` by value at import time (`True`), so `assert GRADIENT_EXECUTION_LOCK is True` passed even if the module lock was deliberately left `False` (while `authorized_gradient_context`'s `finally` block did restore the module lock properly).
   - **Lead Action**: Fixed via `is_gradient_locked()` live module-attribute check + regression test in `tests/test_core_unit.py`.
8. **P2-8: Information boundary discrepancy (`context_ids`)**
   - `context_ids = episode % 4` (evaluator regime ID for `s2` noise scale) entered JEPA `loss_ctx` despite `(O_t, A_t)` registration, and was withheld from GRU. Zero latent/test/`y2` leakage occurred (`val y2` entered only read-only `autograd.grad` checks with no parameter update).
   - **Lead Action**: Documented explicitly; `G-MIXDOG-02` must either remove `context_ids` (inferring regimes strictly from `(O_t, A_t)`) or register observable episode indicators symmetrically across all arms.
9. **P2-9: Stale records & provenance gaps**
   - `GRADIENT_REGISTRATION.json`, `EXECUTION_STATE.json`, `DESIGN_LOG.md`, `FAILURE_AND_COST_LOG.md`, `SHA256SUMS.txt` had not yet been synchronized post-Run 4, and Run 1–4 JSONs were not stamped with git commit hashes.
   - **Lead Action**: Synchronized all records, stamped full Run 1–4 history & audit record, regenerated `SHA256SUMS.txt` and `CHECKPOINT_SHA256SUMS.txt`.

### P3 (Minor / Diagnostic Scope Limitations)
- `G-H3` tilt audits instantiated `tilt_ids=()` (vacuous tilt-to-shared/y check) and passed `prior_operator_pred` vs `prior_innovation_target` in training (`y`-to-encoder `0.0` is genuine and confirmed by `.detach()` + `max_enc_delta = 0.0`).
- `G-H5` applied $T$ and $T^{-1}$ analytically (algebraic identity verification, not empirical representation drift during continued gradient training).
- `G-H4` tested gross poisons (explosive/adversarial flip); subtle bias poisons (`0.2–0.5× RMS`) remained `ACTIVE` at weight `0.07–0.17` without harming test MSE, and encoder immunity under poison was not separately re-trained.
- PPWIT whitening reduced condition number `240–570 → 18–30` (partial whitening); docstring comment claiming matched loss scale is inaccurate.
- Full alone used target-era validation observables for gating & scalar $\gamma$ ($\le 5$ scalars).

## 2. Verified Non-Refuted Facts
- Seeds strictly within `996001–996012`; `0` protected confirmation seeds touched.
- Total measured compute **`0.3124 CPU-h`** (`<= 2.5 CPU-h` cap).
- `G_MIXDOG_01_RESULTS.json` is byte-identical to `G_MIXDOG_01_RUN4_RESULTS.json` and recomputes identically from `g_mixdog_01_roots/root_*.json`.
- Per-model steps strictly `1,800 <= 2,000`; `y`-readout gradients into shared encoder = `0.0` (`216/216` checkpoints, `max_enc_delta = 0.0`); identical `few_idx` `y2` labels across arms; zero latent/test/`y2` leakage into encoder training.
