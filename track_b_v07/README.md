# ProtoMind Track B v0.7

This is a **local reconstruction from dd717f7**, not a recovered copy of Antigravity's uncommitted implementation. See `docs/TRACK_B_V0_7_RECOVERY.md`.

The original v0.5/v0.6 code and results remain unchanged. A/B/C/D retain their v0.6 behavior. E schedules two-action probes inside existing exploratory continuation, after each goal horizon. It targets routed source/target cell transitions using original/current/candidate relation predictions, support boxes, evidence counts, state and uncertainty. No regime name, physics, simulator state or evaluator output reaches the probe policy.

Controls: `E_no_probe` (identical to D), `E_random` (uniform two-action sequences, same nominal action budget), `E_no_uncertainty` (equal relation priority, retains prediction disagreement/support), `E_no_online` (static relation validation with probes).

CPU dependencies: Python 3.13, NumPy, PyTorch, pytest. Recorded exact versions are in each `execution_lock.json`. CUDA was not evaluated.

## Restore the preserved baseline model checkpoints

Download the three official ZIPs identified in `evidence/manifest.json` from Google Drive. Extract each beneath `evidence/formal/E5_seed0`, `E5_seed1`, `E5_seed2`. Each contains `runs/E5-m157-e8101`, `E5-m283-e9301`, or `E5-m409-e10901` and `graph_checkpoint.pt`. Compare SHA-256 before loading. These are trusted user research checkpoints, containing Python objects.

## Run

From the repository root:

```powershell
python -m track_b_v07.validation
python -m pytest track_b_v05_relation_diagnostic/tests -q
python -m track_b_v07.experiment --out results/v07_development --stage development --conditions D E E_random E_no_uncertainty
python -m track_b_v07.experiment --out results/v07_confirmation --stage confirmation
python -m tools.v07_analyze results/v07_confirmation
```

The experiment refuses an existing output directory unless `--resume` is explicit, and verifies protocol/runtime hashes before resuming. To interrupt deliberately at an episode boundary and resume in a new process:

```powershell
python -m track_b_v07.experiment --out results/v07_cli_resume --stage confirmation --conditions E --stop
python -m track_b_v07.experiment --out results/v07_cli_resume --stage confirmation --conditions E --resume
```

Existing v0.6 final-confirmation seeds are excluded. Development offset is 225000; new confirmation offset is 745000. Within each, the environment seed is offset + original model's environment seed + scenario index × 1000. These are **new evaluation seeds with three existing pretrained models**, not new independently trained models.

## Interpretation

Each stationary run uses 16 warmup + 36 planning episodes (624 real actions); each switching run uses 16 + 60 (912 real actions). E replaces at most four continuation actions per episode; it receives no extra environment interaction. It does perform additional model-based search. Oracle reachability is evaluator-only, runs on cloned environments, and is not an agent action budget or policy input.

All-step MSE is on-policy and depends on the actions taken. The post-hoc common dataset is separate, never fed to the agent, and evaluates the final graph in the final regime. Adaptation in the inherited metric means no audit-invalid token remains active; it does not prove reactivation or correct learned recovery, and phase-length values may be right-censored. Do not conflate these quantities or infer broad statistical significance from three model seeds.
