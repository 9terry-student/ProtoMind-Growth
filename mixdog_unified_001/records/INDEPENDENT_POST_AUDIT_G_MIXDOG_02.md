# Independent Adversarial Post-Execution Audit: `G-MIXDOG-02`

- **Auditor**: Independent Read-Only Reviewer (`review-post-g02`)
- **Date (KST)**: 2026-12-02
- **Gradient Steps Executed During Audit**: `0` (strictly read-only inspection + zero-gradient checkpoint replay)
- **Audited Frozen Baseline Commit**: `1d842748d534235f18f9a0c56bb212f7e9a1247a`
- **Overall Audit Verdict**: **`CONDITIONAL_APPROVE`** (P1: `0`, P2: `4`, P3: `5`) → **All 5 Approval Conditions Fulfilled in Final Report, Supplementary Diagnostics (`G_MIXDOG_02_POST_AUDIT_DIAGNOSTICS.json`), Updated Registries, and Final Commit**

---

## 1. Verified Execution Integrity (P1 = 0)

| Audit Area | Verification Evidence | Status |
| --- | --- | --- |
| 1. Frozen code vs execution | `git diff 1d84274` modified only approval fields in `records/GRADIENT_REGISTRATION.json`; all code timestamps precede commit (`01:02:30Z < 01:10:04Z < 01:14:03Z` approval `< 01:14:16Z` smoke); all 24 roots record `git_head = 1d842748...`. Zero-grad reload of all 24 `.pt` checkpoints reproduced every factored, probe, y-head, and GRU metric within `6e-8` and rebuilt banks within `1e-9`. | **PASS** |
| 2. Seeds & config | Exactly 24 `ROOT` commits (`996013–996036`, once each) + 1 `SMOKE` (`996037`). Zero protected, G-01, or F015 seeds. Per-model steps `1,800` (smoke `600`). Replay confirms `n_few=24`. | **PASS** |
| 3. Steps, CPU, ledger, artifacts | 50 ledger records (`25 RESERVE + 25 COMMIT`, `0 ABORT/CRASH/OPEN`), genesis-to-tip SHA-256 chain verified, anchor matches `G_MIXDOG_02_RESULTS.json` tip (`7e3be564...`), registration hash matches. Charged steps `175,200 / 182,400` (`7,200` crash reserve unused), CPU `0.1036 / 0.80 CPU-h`. All 24 checkpoints match `G02_CHECKPOINT_SHA256SUMS.txt` and were written 3–40 ms before `COMMIT`. | **PASS** |
| 4. Information boundaries | Zero `context_ids`; banks see only Eras 1–4 (or Era 1); Era-5 val never updates weights; `y` used only at 24 few-shot indices; latents only in evaluation probes; Era 6 eval-only. | **PASS** |
| 5. Gradient ownership | All 72 JEPA models × 4 checkpoints (`288/288`) strictly `0.0` leakage; encoder unchanged during tilt and y phases (by construction: detach + split optimizers). Note: tilt head feeds no evaluated output, so `G2-H3` is an implementation verification rather than a scientific effect. | **PASS** |
| 6. Controls | `RandomOp-Matched` output-RMS mismatch `<= 2.1e-16`, whitening cond `<= 10.0`, unit-energy innovation exact; `bank_1era_matched` matches sample count (`4 × 480`) and operator count (`4`, weights `~0.25`). | **PASS** |
| 7. Statistical recomputation | Independent t-CIs, bootstrap, Wilcoxon, and leave-one-root-out checks reproduced all 6 preregistered verdicts identically (`4/6 SUPPORTED`, `2/6 NOT_SUPPORTED`). | **PASS** |

---

## 2. Severity-Ranked Findings & Lead Resolutions

### P2 Findings (Reporting, Missing Diagnostics, Control Interpretation)

| ID | Reviewer Finding | Evidence | Lead Resolution (0 Gradient Steps) |
| --- | --- | --- | --- |
| **P2-1** | **`G2-H2` shows coordinate localization, not uniformly better 14D code.** Under isotropic Exact-ML 14D readout, `Full` is not significantly better than controls (`vs RandomOp -0.024 [-0.065, +0.018]`, `vs Passive -0.022 [-0.067, +0.024]`). Fixed 14D Ridge is slightly worse (`+0.033`, `+0.052`, wins `10/24`, `9/24`). The effect resides specifically in the 4D innovation block (`-0.381`, `-0.401`, `22/24` wins) exploited by the two-block Slab+Innov readout (`-0.063 [-0.110, -0.017]` within Full; `innov_share > 0.95` in 17/24 roots). Margin over RandomOp is thin (`ci_hi = -0.016`, `15/24` wins, Wilcoxon `p = 0.049`). | Recomputed from 24 roots | **ACCEPTED IN FULL.** Claim scope in `docs/09` and `docs/00` strictly bounded to *structural localization of novel-law signal into the 4D innovation block + block-aware readout gain*, explicitly noting thin margin over RandomOp and null uniform-14D result. |
| **P2-2** | **Metrics pointing against `G2-H2` omitted from `G_MIXDOG_02_RESULTS.json`.** Frozen `evaluate_g_mixdog_02_verdicts` did not output isotropic `Full vs RandomOp/Passive` or trained gradient y-readout `y2_grad_linear_14d_mse` (where `Full` is worse than `Passive`: `+0.130 [+0.005, +0.255]`, `7/24` wins, `p = 0.037`). | Recomputed from 24 roots | **ACCEPTED IN FULL.** Preserved frozen `G_MIXDOG_02_RESULTS.json` verbatim and added `records/G_MIXDOG_02_POST_AUDIT_DIAGNOSTICS.json` (0 grad steps) + full tables in `docs/09` reporting every negative and neutral contrast openly. |
| **P2-3** | **Weak GRU baseline.** `Matched-Strong-GRU-G2` future-prediction MSE (`0.333`) is worse than all JEPA arms (`0.216–0.223`) in `24/24` roots (`+0.110 [0.100, 0.120]` vs Full), and both `Passive-JEPA` (`-0.136 [-0.182, -0.089]`) and `RandomOp` (`-0.134 [-0.196, -0.071]`) also beat the GRU on isotropic ML 14D. | Recomputed from 24 roots | **ACCEPTED IN FULL.** GRU comparisons are reported strictly as *JEPA architecture vs this GRU baseline*, never as evidence for prior operator knowledge. |
| **P2-4** | **`G2-H6` was uninformative in this world.** Eras 1–4 differ only by a weak `s3` term (gain `<= 0.23`), so inter-era operator spread (`0.145` RMS) ≈ intra-era split spread (`0.141`). Era 6's novel law is disjoint from Eras 1–4. The only gain (`-0.027 [-0.031, -0.022]`, `24/24`) came from 4× sample size / ensembling (`bank_1era_matched` vs `bank_1era_single`). | Recomputed from 24 roots | **ACCEPTED IN FULL.** `G2-H6` `NOT_SUPPORTED` is reported explicitly as *world-design-limited / uninformative*, not as general refutation of multi-era transfer. |

### P3 Caveats (Mechanism, Fragility, Bookkeeping)

1. **`G2-H1` failure mechanism**: Shared latent `h` preserves `s1` (`0.972`), so the drop to `0.659` occurs in the 14D dual code because Full's innovation block shifts from `s1` (`-0.193` vs Passive) to `s3` (`+0.394`). Moreover, `RandomOp-Matched` scores `0.924` on `s1` in dual-code (`24/24` above Full, `-0.265 [-0.295, -0.236]`), so non-suppression in the 14D code cannot be claimed over the energy-matched control. (Documented in `docs/09` & `G_MIXDOG_02_POST_AUDIT_DIAGNOSTICS.json`.)
2. **`G2-H2` background check fragility**: Within-Full `y_bg` Exact-ML vs fixed Ridge 14D passes `<= 0.05` by only `0.004` (`ci_hi = +0.0461`), and dropping any 1 of `11/24` roots pushes `ci_hi > 0.05`. Across arms, Full is ~9% worse than Passive on `y_bg` Exact-ML Slab (`+0.090 [-0.011, +0.191]`) and significantly worse on `y_bg` isotropic ML (`+0.125 [+0.050, +0.201]`, `6/24` wins). (Documented in `docs/09` & diagnostics JSON.)
3. **`G2-H4` subtle poisons are bounded-harm tolerated, not quarantined**: Subtle-0.3x (`0.158`) and subtle-0.5x (`0.126`) are attenuated below healthy (`0.179`) but never quarantined, and defended MSE exceeds clean MSE in `22/24` roots (ratio `1.0038 [1.0025, 1.0051]`). (Documented in `docs/09`.)
4. **`G2-H5` is generic across JEPA arms**: Predictive functional signature drift is lower than raw latent drift not only in Full (`+0.240 [0.226, 0.254]`), but also in Passive (`+0.159 [0.146, 0.172]`) and RandomOp (`+0.141 [0.130, 0.152]`). (Documented in `docs/09` & diagnostics JSON.)
5. **Bookkeeping & external anchoring**: Updated `GRADIENT_REGISTRATION.json` (`executed_gradient_steps: 175200`, `actual_cpu_hours: 0.10355468749999998`, `approval_state: "COMPLETED_DO_NOT_EXECUTE"`), updated `SEED_REGISTRY.json` (`EXECUTED_COMPLETED_2026_12_02_LOCKED`), noted lease-only CPU scope and unlogged batch/LR provenance, and committed ledger, anchor, results, diagnostics, and reports to GitHub + Drive.

---

## 3. Audit Limitation Explicitly Recorded

The auditor could not independently re-run training to re-verify gradient updates without spending extra gradient steps (forbidden). Execution provenance is instead supported by pre-commit file timestamps, clean `git diff 1d84274`, intact 50-record SHA-256 hash chain + anchor, and exact zero-gradient checkpoint replay within `6e-8`.
