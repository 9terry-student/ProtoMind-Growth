# UFR-002 Hypotheses and Verdicts Registry

- **Authoritative Raw Evidence**: `records/UFR002_NONGRAD_RESULTS.json` (preregistered non-grad, seeds `997001–997424`), `records/UFR002_ADVERSARIAL_DIAGNOSTICS.json` (post-hoc controls, seeds `997501–997524`), `records/G_MIXDOG_03_RESULTS.json` & `records/g03_roots/` (DEV 24 roots, seeds `998001–998024`), `records/G_MIXDOG_03_SMOKE_RESULT.json` (non-reporting smoke, seed `998025`), `records/G_MIXDOG_03_AUTHORITY_LEDGER.jsonl`.
- **Executed New Gradient Steps**: `175,200 / 182,400` (`G-MIXDOG-03` completed & permanently locked `COMPLETED_DO_NOT_EXECUTE`; `0.100599 / 0.90 CPU-h`).

## Non-Gradient Preregistered Hypotheses (`U2-H1`–`U2-H12`)

| ID | Preregistered Verdict | Key Metric | Audit Qualification / Boundary |
| --- | --- | --- | --- |
| `U2-H1` | `SUPPORTED` | `GL(16)` err `3.05e-13`; `min_r2=1.000`; `s1` gain `+0.506` | Valid; eliminates OPERA-v1 14D bottleneck |
| `U2-H2` | `SUPPORTED` | `y2` `-53.0%` vs Unif, `-55.6%` vs Rand (`24/24`); `y_bg` `-6.3%` | Valid + D1: parity with OPERA-v1 2-block (`+2.78%` mean, `+0.02%` med) at `0` human indices |
| `U2-H3` | `SUPPORTED` | `O(16)` isotropic err `2.89e-14` | Valid; confirms Counterexample `U2-C1` |
| `U2-H4` | `SUPPORTED` | Opt-fail false spawn `0.0%` (`0/24`), refine `100%` vs naive `100%` | Valid; confirms Counterexample `U2-C2` |
| `U2-H5` | `SUPPORTED` | Structural novelty detection `95.8%` (`23/24`), med `E=752,575` | Valid (Stein PHD+SAVE + odd-monotone tanh e-process) |
| `U2-H6` | `SUPPORTED` | vs Menu `-80.2%`, Quad `-70.6%`, RBF `-75.9%`, RandConcept `-79.1%` | Valid + D2: bounded to `{*, tanh·}` grammar (Level 3); loses to RBF on `|c1|*c2` (`+57.1%`) |
| `U2-H7` | `SUPPORTED` | Null false synth `0.0%` (`0/24`) vs uncalibrated `58.3%` | Valid; confirms Counterexample `U2-C3` |
| `U2-H8` | `SUPPORTED` | Era 5 depth-2 chaining `-53.0%` vs non-chaining (`83.3%` prom) | Valid |
| `U2-H9` | `SUPPORTED` | Diverse `-75.6%` vs `SingleEra-Matched-N`; non-diverse `+0.50%` | Valid; confirms Theorem `U2-M5` & Counterexample `U2-C5` |
| `U2-H10` | `SUPPORTED` *(prereg)* | `-78.5%` vs passive Gaussian, `-91.3%` vs Static | **DOWNGRADED (D3 confound)**: `-1.15%` (`12/24`) vs `Random-Same-Menu` — coverage gain, not EIG |
| `U2-H11` | `NOT_SUPPORTED` | Active `95.8%/100%` vs Passive `100%/100%` | **PRESERVED FAILURE + D4**: subtle poison (`0.8*true+0.6*drift`, passive corr `0.775`) gives active `54.2%` < passive `91.7%` (cause unverified) |
| `U2-H12` | `SUPPORTED` *(prereg)* | Convex FFL `-20.2%` vs best single cell; gross poison `1.000` | **DOWNGRADED (D5)**: loses `+557.4%` vs Joint-Additive Ridge; subtle poison CI upper `1.052` (max `1.076`) exceeds `<= 1.05` threshold |

## Neural Preregistered Hypotheses (`G3-H1`–`G3-H6`, `G-MIXDOG-03` — `COMPLETED_DO_NOT_EXECUTE`)

- **Frozen Pre-Execution Commit**: `f57f31102b62b2f7ba0e0dfab3b68c71925f2e96`; **DEV Seeds**: `998001–998024` (`n=24`), **Smoke**: `998025` (`2,400` steps).
- **Independent Post-Audit (`review-ufr002-g03-postaudit`)**: Execution & Integrity **`PASS`** (`25/25` checkpoints re-evaluated with `0` mismatches, `0` additional gradient steps).

| ID | Preregistered Verdict | Key Metric (`n=24` DEV roots) | Audit Qualification / Root-Cause Diagnosis |
| --- | --- | --- | --- |
| `G3-H1` | `SUPPORTED` | `min_source_r2 = 0.9611` (`[0.9579, 0.9638]`), `s1_r2 = 0.9615` | Meets `>= 0.90` threshold (fixes G-02 `s1` collapse); raw 16D obs gives `R²=1.000`, so ~3.9% encoder loss remains |
| `G3-H2` | `NOT_SUPPORTED` | `y2`: `-55.0%` vs `PASSIVE_UNIF`, `-50.1%` vs `GRU`, `-69.6%` vs `UNTRAINED_SPEC` (`24/24`), `-15.1%` vs `PASSIVE_SPEC` (`20/24`); **`y_bg`: `+15.3%` (`[+0.5%, +30.5%]`, `8/24` — FAIL `<= +3%`)** | **PRESERVED FAILURE**: 20D code has effective rank 16; unregularized spectral whitening amplifies 4 near-null dirs (0.03% var). Top-16 truncation drops `y_bg` `0.827 -> 0.583` (`< PASSIVE_UNIF 0.752`). Raw obs beats trained encoder on `y2` (`23/24`) & `y_bg` (`24/24`). |
| `G3-H3` | `NOT_SUPPORTED` | vs own base: `-12.3%` (`[-16.3%, -8.1%]`, `22/24` — FAIL `< -10%`); vs `NO_TILT`: **`+71.9%` (`[+65.3%, +78.8%]`, `0/24` — FAIL `<= +5%`)**; `offline_inquiry_mean_eig = 3.170` | **PRESERVED FAILURE**: base overfit Era 2 (`0.58 -> 4.06`) & frozen; tilt lacks `z_t` (optimal linear on `(base_pred, a)` gives `5.28 > NO_TILT 4.48`) & overfits Era 3 (`1.68 -> 7.72`); `NO_TILT` improves `s1_r2_post_era3` (`+0.010`, `24/24`); inquiry metric equals `1/4 ||Δtilt||²`. |
| `G3-H4` | `DESCRIPTIVE_REPORTED` | P1 `y2`: `0.2820` (spec) / `0.4445` (unif) vs `GRU` `0.6689`; P2 `era3`: `NOUS 7.7183` / `NO_TILT 4.4832` vs `GRU 3.8844` (`+98.6%` / `+15.1%`) | Reported honestly; audit notes `GRU` had seq_len=1 from zero state (`weight_hh_l0` unchanged in 25/25 checkpoints = single-step gated MLP). |
| `G3-H5` | `SUPPORTED` | `24/24` `max_tilt_to_enc=0.0`, `max_y_to_enc=0.0`, `tilt_grad>0`; `0` OPEN/ABORT/CRASH; combined CPU `0.100599 <= 0.90`; `24/24` COMMIT `7,200` steps | Verified end-to-end by runner & independent post-audit (`25/25` checkpoints matched). |
| `G3-H6` | `SUPPORTED` | `G3-H2` & `G3-H3` preserved verbatim as `NOT_SUPPORTED` | Audit P3 note: evaluator hardcodes `True`, but unmodified frozen thresholds & raw verdicts independently verified. |
