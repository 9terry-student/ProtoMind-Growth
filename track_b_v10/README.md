# ProtoMind v0.10

Local CPU compositional knowledge learning, conditional relation fitting, and multi-step relational chaining, based on the unchanged v0.9 commit `51321d01dc84a882352561c51ab424a608645918`.

```powershell
python -m pytest track_b_v10/tests track_b_v09/tests track_b_v08/tests track_b_v071/tests -q
python -m track_b_v10.experiment --stage development --models 0 3 --out results/v10_development_reproduction
```

The delivered development/confirmation results are immutable evidence; use a fresh output directory for reproduction. Confirmation requires the shipped freeze digest:

First extract the complete delivery ZIP: `evidence/v09/checkpoints/model0.pt` through `model4.pt` must exist. Git stores their manifests, while the ZIP/Drive backup stores the trusted binary checkpoints.

```powershell
python -m track_b_v10.experiment --stage confirmation --out results/v10_confirmation_reproduction
python -m tools.v10_analyze --out results/v10_confirmation_reproduction
python -m tools.v10_intervene --out results/v10_confirmation_reproduction
python -m tools.v10_verify --out results/v10_confirmation_reproduction
python -m tools.v10_legacy_regression --out results/v10_confirmation_reproduction
python -m tools.v10_benchmark --out results/v10_confirmation_reproduction
```

After interruption, repeat the identical command with `--resume`. Four-episode atomic checkpoints store optimizer groups, dynamic blocks, replay/hold pools, active episode banks, random state, raw experience and eight coefficient snapshots. Startup validates runtime/protocol, bootstrap hashes and checkpoint SHA-256. Do not load untrusted pickle checkpoints.

The experiment exposes only numeric episodes to the learner and numeric start/goals to the planner. All oracle work stays in `worlds.py` and the experiment evaluator. `neural` / `all_pairs` / `v09_all_pairs` match parameters exactly (`3,426`), as do `neural_small` / `static`. Growth operates under the same maximum parameter and prediction-row budget; gate work and measured timing are reported separately. No Colab or GPU is required for this measured CPU workload.
