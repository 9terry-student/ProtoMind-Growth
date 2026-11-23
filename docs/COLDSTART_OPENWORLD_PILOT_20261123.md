# Track B — Cold-Start Open-World Pilot (Development Only)

- Date: 2026-11-23 KST
- Base: `e21fa5bb02816df5dd2ea6eb4d9927078783ddac` (v0.10.10, not changed)
- Status: **DEVELOPMENT_ONLY**; official frozen confirmation seeds/runs: **0**
- Hypothesis: `H-B-OPEN-WORLD-001`
- Program authority: original constitution `docs/RESEARCH_CONSTITUTION.md`; Origin `docs/TRACK_B_ORIGIN_RESEARCH_PROGRAM.md`

## Isolated reproducible artifact

[Drive ZIP](https://drive.google.com/file/d/1KEZK9_7vZrXxqXNslZ75c0W8DIqHNlrq/view) in [separate archive folder](https://drive.google.com/drive/folders/1wgxS5G0Qz3H97cv5p1GLHFueZh-ANhpo).

ZIP SHA-256 (local + Drive raw readback): `41e640d89b599dd80524dff6a3319ecb48218c434bdf7f4417f6571575801d5e`. Internal manifest: 12/12 SHA-256 verified. No modifications to frozen v0.10.10 code. This branch is an **index only**; executable source, Korean prior audit, research protocol, report, raw prediction-precommit JSONL and tests are in the Drive ZIP.

## Executed development scope

- New independent *development* seeds: `111,222,333,444,555,666` — none in the 455 prior exclusion registry checked.
- 3-bit observation, 3 actions, 60 environment steps per policy/seed; 7 policies and 6 seeds (42 policy/seed trials); zero external goals.
- Bayesian-style posterior over a **human-specified** small function grammar. Core is empty-initialized, numeric and nonlinguistic, and receives no hidden rule.
- Action-before-observation predicted outcomes and alternative candidate contrasts logged per intervention. Python unittests **17/17** pass.
- Cross-process `PYTHONHASHSEED=0,42,1337`: byte-identical pre-action trace digest `25353f2a63a33c649c03f4b5b9ccb739233f994e9dde3a483fb894f37de300f4`.
- External evaluator generated 4 distinct structural mechanism families × 3 world seeds (12 programs). These newly created worlds are **not** trained/evaluated in the main policy comparison. Provenance: `EXTERNAL_RESEARCH_AGENT`, not Core-generated.

## Outcomes and negative findings

Mean expected-outcome Brier (lower is better):
- random `0.02442`, fixed `0.02411`, surprise `0.02702`, progress `0.02341`, progress-with-question-path-removed `0.02160`, no-memory `0.22222`.
- Surprise noise-action share `0.4639` versus progress `0.2333`, but question bonus **did not help**; the no-question-score ablation was better.
- Trained model Brier on same family `0.02341`; permuted/inverted sensors `0.42227`, worse than fresh `0.22222` (negative transfer).
- After learning changed dynamics, original-world Brier degraded `0.02341 → 0.12104` (interference).
- No autonomous discovery of new hypothesis grammar, no Core-created worlds, no full planning evaluation, no compute-matched general neural/legacy Track B benchmark, no independent confirmation. **Do not claim general open-world intelligence.**

## Follow-up

Before independent freeze: implement fair matched-compute neural and existing Track B comparisons; test question causal value and learnability-versus-noise under harder worlds; add context-aware memory and sensor transformation/representation alignment; add policy-independent environment/goal generator and independent evaluation. Register sample size, negative controls and compute budget before drawing new confirmation seeds.
