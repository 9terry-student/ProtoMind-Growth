# PGC-001 Pre-registration: grounded knowledge reuse and compounding

Registered before any confirmatory world (seeds 9101–9110) is generated or run. Pilot worlds 9001 and 9002 are calibration only and never vote.

## Question

In an external world of numeric phenomena with hidden compositional structure, does a minimal {S, K} Core that promotes its own prediction-tested explanations into construction atoms (a) identify more phenomena than matched-compute controls, (b) because of the content of that knowledge rather than library growth alone, and (c) through chains in which acquired knowledge is necessary for later knowledge?

## Definitions

- **Phenomenon**: a hidden function N→N (24 per world) or N²→N (8 per world), sampled by `pgc/world.py` (EVALUATOR_ONLY). The Core sees only arity, probe domain (unary 0..6, binary {0..3}²) and paid observations.
- **Explanation**: a construction over the current library whose decoded outputs match every observation. It is **established** when it is the shortest consistent construction, has at least 4 observations, and has passed at least one risky prediction (an observation at an input not yet seen, predicted before observing).
- **Correct identification**: an established explanation that the independent de Bruijn normaliser (`protomind_core.verifier.db_normalize`, not the Core's reducer) shows equal to the hidden function on unary inputs 0..9 or binary {0..4}² wherever the true value is ≤ 300, with no unresolved evaluation.
- **DL-necessity** of an acquired parent atom b of atom a promoted after period q: no construction over library(q) minus b, of size ≤ size(a), is correct on the full probe domain. **Frontier-necessity**: none of size ≤ the period's started enumeration size. Searches are capped at 60,000 evaluations each; a capped search is undetermined, never necessary.
- **Correct-chain depth**: longest chain of DL-necessary links between explanation atoms whose explanations are evaluator-correct.

## Conditions (all share world, Core seed, initial battery, budgets)

| Condition | Library growth | Probe input choice |
|---|---|---|
| `full` | established explanations become atoms | max disagreement among the 6 shortest consistent candidates |
| `noreuse` | none (S, K only) | as full |
| `intrinsic` | yoked to full's per-period promotion count; smallest description-length, intrinsically relevant behaviours (legacy Core principle) | as full |
| `random` | yoked to full's per-period count and sizes; uniformly random seen behaviour of the same size | as full |
| `probe_random` | as full | uniform among unobserved inputs |

## What the pilot already showed

The confirmatory run is a replication on fresh worlds, not a first look. Under the pilot's evaluation-count budget, correct identifications were full 29/29, probe_random 29/28, noreuse 13/16, intrinsic 11/13, random 7/10 (worlds 9001/9002). Hypotheses H1–H3 were written into the design before the pilot; the pilot changed only the budget unit.

## Budgets (fixed after pilot)

12 periods; 25,000,000 reduction allocations per period (cumulative cap checked during construction, so overruns carry into the next period); 8 probes per period plus a 3-input initial battery per phenomenon. The pilot used an evaluation-count budget, under which `full` consumed 2.4× the allocations of `noreuse`; the allocation budget replaces it to match actual reduction work.

## Hypotheses and decision rules (10 worlds, exact one-sided sign-flip test on per-world differences)

- **H1** full > noreuse in correct identifications: supported iff full wins in ≥ 7/10 worlds, mean difference > 0 and p ≤ 0.05.
- **H2a** full > intrinsic, **H2b** full > random: same rule, each separately.
- **H3** compounding: supported iff ≥ 5/10 worlds contain a correct-chain depth ≥ 3 under DL-necessity. Frontier-necessity depths are reported alongside.
- **H4 (secondary)** probe design: probe_random minus full in false establishments, and full minus probe_random in correct identifications, same test; reported, not part of the primary verdict.
- **Robustness (secondary)**: full's correct count at the last period whose cumulative Core CPU does not exceed noreuse's total Core CPU, minus noreuse's final count; reported with the same test.

A result whose interval or test does not clear a rule is reported as not supported, not as equivalence. No seed is replaced, no criterion changed after observation; failed or interrupted lifetimes are kept and reported.

## Seeds

Pilot (non-voting): 9001, 9002. Confirmatory: 9101–9110. World seed = Core seed.

## Authority and resources

Gradient-free CPU research; no gradient training, GPU, paid service or oracle input to the Core. Registered cap for PGC-001 including pilot, failures and analysis: 20 CPU-hours on the local 8-core host; at most 6 concurrent lifetimes.

## Analysis code

`pgc/analyze.py` as committed with this registration.
