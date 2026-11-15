# ProtoMind v0.9

Local CPU continual residual learning and bounded relation growth, based on the
unchanged v0.8 commit `7d0195de039eae75d9b97f754b19897beeddde7c`.

```powershell
python -m tools.v09_bootstrap
python -m pytest track_b_v09/tests track_b_v08/tests track_b_v071/tests -q
python -m track_b_v09.experiment --stage development --models 0 3 --out results/v09_development_reproduction
```

The delivered development/confirmation results are immutable evidence; use a fresh
output directory for reproduction. Confirmation requires the shipped freeze digest:

First extract the complete delivery ZIP: `evidence/v09/checkpoints/model0.pt`
through `model4.pt` must exist. Git stores their manifests, while the ZIP/Drive
backup stores the trusted binary checkpoints.

```powershell
python -m track_b_v09.experiment --stage confirmation --out results/v09_confirmation_reproduction
python -m tools.v09_analyze --out results/v09_confirmation_reproduction
python -m tools.v09_verify --out results/v09_confirmation_reproduction
python -m tools.v09_legacy_regression --out results/v09_confirmation_reproduction
python -m tools.v09_benchmark --out results/v09_confirmation_reproduction
```

After interruption, repeat the identical command with `--resume`. Four-episode atomic
checkpoints store optimizer groups, dynamic blocks, replay/hold pools, random state,
raw experience and eight coefficient snapshots. Startup validates runtime/protocol,
bootstrap hashes and checkpoint SHA-256. Do not load untrusted pickle checkpoints.
The optional `--limit` is a separate debug protocol and is not a confirmation setting.

The experiment exposes only numeric episodes to the learner and numeric start/goals
to the planner. All oracle work stays in `worlds.py` and the experiment evaluator.
`neural` / `all_pairs` match parameters exactly, as do `neural_small` / `static`.
Growth operates under the same maximum parameter and prediction-row budget; gate
work and measured timing are reported separately. `no_replay` removes historical
SGD sampling, while retaining the structural gate's independent validation memory.
`no_relations` removes new relational residuals, retaining inherited v0.8 relations.
No Colab or GPU is required for this measured CPU workload.
