# UFR-002 Hypotheses and Verdicts Registry

- **Authoritative Raw Evidence**: `records/UFR002_NONGRAD_RESULTS.json` (preregistered, seeds `997001–997424`), `records/UFR002_ADVERSARIAL_DIAGNOSTICS.json` (post-hoc controls, seeds `997501–997524`).
- **Executed New Gradient Steps**: `0`.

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

## Proposed Neural Hypotheses (`G3-H1`–`G3-H6`, `G-MIXDOG-03`)

- Status: `PENDING_USER_APPROVAL` (`0` gradient steps executed). Frozen criteria and evaluator (`experiments/run_g_mixdog_03.py::evaluate_g3_verdicts`) recorded in `records/RESEARCH_PLAN.md` and `docs/05_G_MIXDOG_03_EXECUTION_PROPOSAL_KO.md`.
