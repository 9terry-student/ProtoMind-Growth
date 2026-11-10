
# Track B v0.5 Relation Identification Diagnostic

Independent diagnostic package layered on top of frozen **ProtoMind Track B Origin v0.5** (`track_b_v05`).

## Research Question

> Do the approved edges in the v0.5 Functional Concept Graph capture genuine cross-action interactions in the environment, or do they compensate for world-model / concept-cell prediction residuals and observation-history artifacts?

All existing `track_b_v05` source files and result artifacts remain untouched.

## Running Tests and Diagnostics

Run from the root directory containing `track_b_origin`, `track_b_v02`, `track_b_v03`, `track_b_v04`, `track_b_v05`, and `track_b_v05_relation_diagnostic`:

```bash
# 1. Run all diagnostic unit and contract tests (works with NumPy + pytest, even without PyTorch)
python -m pytest -q track_b_v05_relation_diagnostic/tests

# 2. Run standalone physical predecessor probe & synthetic diagnostic bundle
python -m track_b_v05_relation_diagnostic.run --mode standalone --out diagnostic_output/standalone

# 3. Audit a single completed v0.5 run directory (read-only on source directory)
python -m track_b_v05_relation_diagnostic.run \
    --mode audit-run \
    --run-dir evidence/cpu/E5-m157-e8101 \
    --out diagnostic_output/E5-m157-e8101

# 4. Audit a full v0.5 confirmation suite (compares E5 29 approvals vs E5-Null 27 approvals)
python -m track_b_v05_relation_diagnostic.run \
    --mode audit-suite \
    --suite-dir evidence/cpu \
    --out diagnostic_output/suite_cpu

Output Files

Every diagnostic execution writes three structured JSON artifacts to --out:

  - interaction_diagnostics.json: Full per-edge metrics across Diagnostics A, B,
    C, and D with experience IDs.
  - relation_classification.json: Preserved v0.5 status alongside the new
    diagnostic verdict and supported mechanism flags.
  - diagnostic_summary.json: Aggregate counts, physical probe verification, and
    comparison against v0.5 reference baselines.

