# Track B Origin v0.5

Extract the official v0.5 Source ZIP into a clean directory. It includes all v0.4 release source files. Install Python, PyTorch, NumPy, psutil and pytest in the execution environment.

    python -m pytest -q track_b_origin/tests track_b_v02/tests track_b_v03/tests track_b_v04/tests track_b_v05/tests
    python -m track_b_v05.experiment --out evidence/cpu
    python -m track_b_v05.inspect evidence/cpu/E5-m157-e8101 --edge 1
    python -m track_b_v05.compare evidence/cpu evidence/cuda evidence/device_comparison.json

`--stop` writes the trained backbone checkpoint. Use `--resume` in a new process to continue. `--pilot` uses a separate seed family. The Kaggle notebook verifies its source payload and requires two Tesla T4 devices. Each GPU runs regressions, fresh training, resumed training and frozen comparison against CPU.

Concept lineage, evidence provenance and executable relations are separate files. The inspector joins immutable relation revisions and endpoint snapshots with the experience index, plan, intervention and transfer logs. See `protocol.json` for priors, criteria and experimental limits. Use only trusted checkpoints.
