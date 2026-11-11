# v0.7.1 Active Probing Mechanism Audit & Information-Gain Correction

Baseline: `68028d62973eef988c58738e569945ed2b90eeeb`. All v0.5/v0.6/v0.7 packages and results remain unchanged.

First, five tests and a runtime timeline reproduce the legacy effect-energy score, premature observation flag, stable-relation spending, fixed validation lag and horizon/continuation boundary. The old v0.7 confirmation seed 753101 is used only for those preserved-code audit reproductions.

The correction uses approximate categorical-hypothesis/observation mutual information with symmetric Gaussian cubature, online noise estimates, episode-tempered likelihood and posterior discounting. Hypotheses are null, original and available revision; identical hypotheses have zero information. Candidate revisions are identified by coefficients and support as well as revision number. Outcome telemetry is written after receiving the real environment output. Routed cell matches are called predicted route matches, not observed physical causal transitions.

Conditions: D (preserved online control), E (preserved active probe), R (preserved random probe), I (corrected information/cost + adaptive budget + early validation), I_no_info (remove information score, retain other gates/costs), I_no_early (fixed schedule), I_fixed_budget (fixed cap), I_no_feedback (exclude probe rows from monitor inference while retaining their original histories/routing and posterior telemetry).

Early validation is an episode-end trigger after two distinct new surprise/support episodes; original monitor approval thresholds and disjoint episode partitions are retained. No regime identity, physical equations or heldout labels reach the learner. This schedule is not a sequentially calibrated significance test.

Primary delay counts real experience to an evidence-backed correct predictive USE/MASK decision persisting two episodes. Initial phase includes the 192 shared warmup actions, including decisions already made in warmup; later phases count from their true change point. Unresolved cases are censored. Gold labels use independent common reference data, not the agent posterior. Ambiguous edges are excluded with denominators reported. Predictive utility is distinct from physical causality.

The followup metric uses the same phase offsets 1–8 for every policy. Switching runs use post-change phases only. Counterfactual next-plan logs and the no-feedback ablation inspect the continuation→evidence→validation→next-plan path. They cannot make continuation affect its already-scored same-episode goal.

New development offset: 2250000. New confirmation offset: 6250000. New unit-test offset: 9250000. Seed = offset + original model environment seed + scenario index × 1000. The existing three pretrained models are reused, not newly trained.

```powershell
python -m track_b_v071.validation
python -m tools.v071_mechanism_audit
python -m tools.v071_parallel --stage development --out results/v071_development --conditions D E I I_no_info
python -m tools.v071_parallel --stage confirmation --out results/v071_confirmation
python -m track_b_v071.experiment --stage confirmation --out results/v071_cli_resume --conditions I --stop
python -m track_b_v071.experiment --stage confirmation --out results/v071_cli_resume --conditions I --resume
```

Original checkpoints and hashes: `evidence/manifest.json`. Exact CPU versions, runtime fingerprints and full protocol are stored with each execution. Do not select policies on the old v0.7 confirmation seeds or on the new confirmation results.
