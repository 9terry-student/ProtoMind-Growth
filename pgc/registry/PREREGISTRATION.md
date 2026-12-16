# PGC-001 Pre-registration: grounded knowledge reuse and compounding

**Version 2 (current).** Registered before any version-2 confirmatory world (seeds 9201–9210) is generated or run. Pilot worlds 9001, 9002 and engineering smoke worlds 9003, 9004 are non-voting.

## Amendment log

- **v1** (commit `0cacd99`) registered seeds 9101–9110. A blind adversarial review of the v1 code, completed while the v1 run was in progress, found defects that could change verdicts: binary functions screened only as unary (`elif`), construction-limit failures masking numeric read-outs, necessity provenance taken from later re-discoveries instead of first construction, same-period promotion order rewriting provenance, and evaluator step limits counted as wrong answers. The v1 run was cancelled after 13.5 minutes; its two completed lifetime files are preserved unopened in `results/confirmatory_v1_aborted_unopened/` and never analysed. Seeds 9101–9110 are retired, not reused.
- **v2** fixes those defects and splits H3. A first v2 draft replaced the structural chain test with a counterfactual-lifetime test after an engineering smoke run suggested single-parent ablation rarely blocks later explanations. The fix recheck then found that this draft stored atom indices instead of bit masks in the provenance record (so the wrong parents were ablated and `gen1` leaked second-generation atoms). After that fix, the same non-voting smoke world 9004 showed 23 of 31 parent links DL-necessary, correct-chain depth 3, provenance generations up to 3, and yet `gen1` identified as many phenomena as `full` (24 vs 24). Structural dependence inside one developmental trajectory and counterfactual developmental necessity are different claims, so both are registered (H3a, H3b) with a fixed joint interpretation. Other hypotheses, rules and budgets are unchanged.

## Question

In an external world of numeric phenomena with hidden compositional structure, does a minimal {S, K} Core that promotes its own prediction-tested explanations into construction atoms (a) identify more phenomena than matched-compute controls, (b) because of the content of that knowledge rather than library growth alone, and (c) through chains in which acquired knowledge is necessary for later knowledge?

## Definitions

- **Phenomenon**: a hidden function N→N (24 per world) or N²→N (8 per world), sampled by `pgc/world.py` (EVALUATOR_ONLY). The Core sees only arity, probe domain (unary 0..6, binary {0..3}²) and paid observations.
- **Explanation**: a construction over the current library whose decoded outputs match every observation. It is **established** when it is the shortest consistent construction, has at least 4 observations, and has passed at least one risky prediction (an observation at an input not yet seen, predicted before observing).
- **Correct identification**: an established explanation equal to the hidden function on unary inputs 0..9 or binary {0..4}² wherever the true value is ≤ 300. Each input is evaluated by the independent de Bruijn normaliser (`protomind_core.verifier.db_normalize`); an input it cannot resolve is retried once with the Core's reducer under much larger limits (counted as a fallback input). Any input still unresolved makes the identification not correct; it is reported as unresolved, not as false.
- **False establishment**: an establishment whose explanation disagrees with the truth on at least one resolved input.
- **Provenance generation** of an explanation atom: 1 if its first construction used only S and K; otherwise 1 + the largest generation among the acquired atoms used in its first construction.
- **Single-parent necessity**: for an atom first constructed in period q with size k, an acquired parent b is DL-necessary if no construction over library(q) minus b, of size ≤ k, passing the Core's own screening rule, is correct on the full probe domain; frontier-necessary if none of size ≤ period q's started enumeration size. Searches are capped at 60,000 evaluations; a capped search is undetermined, never necessary. Correct-chain depth is the longest chain of such links among evaluator-correct explanation atoms.

## Conditions (all share world, Core seed, initial battery, budgets)

| Condition | Library growth | Probe input choice |
|---|---|---|
| `full` | established explanations become atoms | max disagreement among the 6 shortest consistent candidates |
| `noreuse` | none (S, K only) | as full |
| `intrinsic` | yoked to full's per-period promotion count; smallest description-length, intrinsically relevant behaviours (legacy Core principle) | as full |
| `random` | yoked to full's per-period count and sizes; uniformly random seen behaviour of the same size | as full |
| `probe_random` | as full | uniform among unobserved inputs (which phenomena are probed is still ranked as in full) |
| `gen1` | only explanations of provenance generation 1 become atoms; higher-generation explanations are still established but never reused | as full |

## What the pilot already showed

The confirmatory run is a replication on fresh worlds, not a first look. The pilot ran the v1 code (with the defects listed above). Under the pilot's evaluation-count budget, correct identifications were full 29/29, probe_random 29/28, noreuse 13/16, intrinsic 11/13, random 7/10 (worlds 9001/9002). Hypotheses H1–H3 were written into the design before the pilot; the pilot changed only the budget unit.

## Budgets (fixed after pilot)

12 periods; 25,000,000 reduction allocations per period (cumulative cap checked during construction, so overruns carry into the next period); 8 probes per period plus a 3-input initial battery per phenomenon. The pilot used an evaluation-count budget, under which `full` consumed 2.4× the allocations of `noreuse`; the allocation budget replaces it to match actual reduction work.

## Hypotheses and decision rules (10 worlds, exact one-sided sign-flip test on per-world differences)

- **H1** full > noreuse in correct identifications: supported iff full wins in ≥ 7/10 worlds, mean difference > 0 and p ≤ 0.05.
- **H2a** full > intrinsic, **H2b** full > random: same rule, each separately.
- **H3a** structural compounding: supported iff ≥ 5/10 worlds have, in `full`, a correct-chain depth ≥ 3 under DL-necessity. Frontier-necessity depths are reported alongside.
- **H3b** counterfactual compounding beyond one level: full > gen1 in correct identifications, same rule as H1.
- **Joint reading of H3, fixed in advance**: H3a and H3b supported — knowledge built from acquired knowledge is both used and causally productive; H3a only — chains are used inside the trajectory but development without second-generation reuse compensates by other routes; H3b only — second-generation reuse helps without single-parent necessity (redundant chains); neither — no evidence of compounding beyond one level in this world.
- No correction for multiple hypotheses is applied; each rule is reported on its own.
- **H4 (secondary)** probe design: probe_random minus full in false establishments, and full minus probe_random in correct identifications, same test; reported, not part of the primary verdict.
- **Robustness (secondary)**: for each control in noreuse, intrinsic, random and gen1, full's correct count at the last period whose cumulative Core CPU does not exceed that control's total Core CPU, minus the control's final count; same test, reported beside H1–H3.

A result whose interval or test does not clear a rule is reported as not supported, not as equivalence. No seed is replaced, no criterion changed after observation; failed or interrupted lifetimes are kept and reported.

## Seeds

Pilot (non-voting): 9001, 9002. Engineering smoke (non-voting): 9003, 9004. Retired with v1: 9101–9110. Confirmatory v2: 9201–9210. World seed = Core seed.

## Authority and resources

Gradient-free CPU research; no gradient training, GPU, paid service or oracle input to the Core. Registered cap for PGC-001 including pilot, failures and analysis: 20 CPU-hours on the local 8-core host; at most 6 concurrent lifetimes. Spent before v2: pilot 3.4 CPU-h, cancelled v1 run ≤ 1.35 CPU-h, engineering smoke ≈ 0.2 CPU-h.

## Analysis code

`pgc/analyze.py` as committed with this registration.
