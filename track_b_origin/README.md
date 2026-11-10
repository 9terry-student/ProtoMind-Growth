# ProtoMind Track B Origin v0.1

Python 3.11+ with PyTorch and NumPy. Run commands from the directory containing the extracted package.

```bash
python -m pip install -r track_b_origin/requirements.txt
python -m pytest track_b_origin/tests -q
python -m track_b_origin.tools.run --out cpu_results
python -m track_b_origin.tools.inspect_trace cpu_results/E0-progress_cells-m137-e2101/trace.jsonl
python -m track_b_origin.tools.build release
```

`--seed-index 0 --environment E0 --arm progress_cells --steps 384 --stop-at 181` runs a small interruption example. Invoke the same command without `--stop-at` and with `--resume` to continue. Use the same device type, configuration and trusted local checkpoint. A run directory has one writer. For Kaggle, choose GPU T4 ×2 and enable internet for optional Google Drive upload. Attach the existing `RCLONE_CONF_B64` secret to this notebook if automatic upload is desired. To resume a previous Kaggle job, copy the trusted `origin_workers` tree (including checkpoints and journals) into the writable output root before running the second cell.

## Design and experimental protocol

E0 is deterministic with coupled, state-dependent action effects. E1 has nonlinear coupling, a hidden state coordinate, a changing regime and exogenous noise that one action amplifies. Both expose six unnamed floats and five integer actions. Policy I/O is numeric only. The runner owns the simulator, seed, split membership, trace and researcher-only audit labels. The separate researcher path reads the trace and can branch from a cloned simulator and noise stream.

A 3-observation, 2-action history goes through a randomly initialized MLP with a 24-dimensional representation. A conditional diagonal Gaussian head predicts the next vector. Adam learns only from policy-generated transitions in replay. Exploration uses either uniform choice, online pre-update prediction error or positive error reduction across two sequential windows, discounted by a standard-error estimate. Both active policies include the same count bonus, predicted change term and random-action rate. Comparing the complete policies identifies their aggregate behavior in these environments. Per-policy replay and estimator windows are affected by the policy's own data distribution.

The numerical router selects at most one action-conditional residual specialist. The specialist is a locally tapered affine correction with an observed anchor, a distance-based radius and ridge coefficients. Candidate anchors maximize a persistent residual signal or recurrence-weighted signal in online neighborhoods. Independently seeded Hold, cross-variant and protection folds gate promotion, revision and retirement. The registry keeps old revisions. Hold and rejected weights do not participate in the live route. The base network learns from the same replay whether cells are active or bypassed at evaluation. Track A's string-based StudentRouter, witness contract, training artifacts and pretrained weights are outside the experiment. This package implements the Hold, Live, Snapshot and rollback semantics independently.

Online budgets are 1,024 actions per arm and seed. At 75% of budget a new simulator seed and variant are introduced. Model/environment seed pairs are 137/2101, 271/3301 and 389/4901. The proposal threshold and experiment protocol are shared across final arms. Monitor datasets supply learning curves and retention estimates. Hold/protection/transfer-dev splits use new seeds on each review. Final and transfer-final files are generated after training. The latter changes simulator coefficients and seed within each family. All paired arms share evaluation seeds. The explicit generation-disabled arm duplicates the active noncell protocol as a negative control. Bypassing cells in the trained cell arm matches its replay and backbone updates. The per-candidate fixed-center fit matches local coefficient count, fit rows and ridge procedure, while same-size zero replacement tests the learned correction with routing preserved.

## Reading an evidence bundle

- `config.json` defines a run and gives the model/environment seeds and starting cell count.
- `trace.jsonl` joins observation, predictions for all actions, route candidates and scores, actual action, observed result, error, training and cell lifecycle on experience ID. Proposal fit IDs refer to earlier online experiences. Validation IDs join `splits/hold*.npz`. Event order and numeric step are the timeline.
- `splits/*.npz` holds numeric histories, actions, observations and research categories for evaluation only. Source is encoded in the sample ID.
- `interventions.json` holds per-cell predictions under ablation, zero replacement and bounded forced routing plus one-step matched simulator outcomes for all alternate actions. Scored-branch intervention holds random exploration aside. `transfer_interventions.json` evaluates the same prediction interventions on variant 2.
- `result.json` holds prediction error, uncertainty diagnostics, five-step free-running error, category coverage, runtime, resource counters, replay hashes, cell reuse and forgetting measures.
- `checkpoint.pt` includes model, optimizer, registry, replay, policy, simulator and RNG states. Load trusted files only.

Logged paths and deterministic interventions identify the behavior of this implementation at the measured states. Semantic interpretation, independence of time-correlated samples and generalization beyond these families require additional evidence.

