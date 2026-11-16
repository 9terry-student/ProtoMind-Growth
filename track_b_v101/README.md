# ProtoMind v0.10.1 blind transfer study

Antigravity's recovered code is preserved in commit `8d541e7`. Existing v0.10 is called directly as a baseline. No synced `sources/` files are modified.

Use the final Drive ZIP for a standalone restoration, including the five bootstrap models, every raw experience file, and all resumable `.pt` files. Git tracks code, raw `.npz`, JSON/CSV metrics and checkpoint digests; model binaries are in the ZIP. The Korean report is `docs/TRACK_B_V0_10_1_REPORT_KO.md`.

Runtime measured locally: Python 3.13, numpy 2.5.3, torch 2.12.1+cpu, pytest 9.1.1. The inherited requirements are in `track_b_v10/requirements.txt`. Matplotlib is only needed to render figures. All experiments run on local CPU through PowerShell.

```powershell
python -m pytest track_b_v101/tests -q
python -m track_b_v101.experiment --out results/v101_confirmation --seed-file docs/v101_confirmation_seeds.json --workers 2
python -m tools.v101_analyze results/v101_confirmation
python -m tools.v101_verify results/v101_confirmation --confirmation
```

Existing completed runs are skipped. Incomplete runs resume from atomic checkpoints every16 episodes. The112 and128 states are also stored separately. Code, protocol, seed or bootstrap changes reject continuation. Do not regenerate confirmation seeds or run one-time migration tools (`v101_repair.py`, `v101_world_repair.py`) against current source.

`protocol.json` fixes the policy and all evaluation criteria. `docs/v101_confirmation_freeze.json` records source and bootstrap hashes before the final seeds were drawn; `docs/v101_confirmation_seeds.json` records the later seed draw and published freeze commit. Prior seed191000000 and all inspected worlds are development only. Final worlds are never replaced, including worlds with no eligible compositional goals.

The learner receives numeric Episode history/actions/outcomes only. World parameters, relation truth, topology tags, simulator, counterfactual intervention and oracle are confined to the evaluator. This is transfer within a bounded diagonal-transition/single-axis hinge family, not arbitrary-physics inference.

`experience_s*.npz` stores each common environment stream once: history `(144,28)`, actions `(144,16)`, outcomes `(144,16,6)`. Run JSONs store every approval event, independent fit/hold identifiers, all prediction and plan traces, relation truth used only for scoring, and compute/memory budgets. Undefined precision or task success remains null. `analysis.json`, `metrics.csv` and `integrity.json` contain summary metrics and independent checks.

`all_pairs` and `growth` use the same estimator and gate. Only allocation differs; identical common weights and predictions are verified. The auxiliary SGD head is counted but its outputs are disabled in blind predictions. Numeric node banks and LUT memory are reported separately. Relation removal and slot shuffle intervene on the exact trained growth learner; they are vacuous if no relation was discovered. No high-success claim is made from such a control.
