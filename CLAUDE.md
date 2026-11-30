# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

NOUS-JEPA independent DEV research (FOUNDATION studies R003 → R007) on the `ProtoMind-Growth` GitHub repo.
Each study lives on its own branch `research/nous-jepa-f00N-*`, starting from the previous study's head:
f004 `4cc114a` → f005 `e039eb5` → f006 `46afebd` → f007 (`research/nous-jepa-f007-knowledge-formation`).
These branches are never merged into an official branch. Each study has a separate local workspace
(`C:\Users\Home1\NOUS_R00N\repo`, a partial clone) and a Drive output folder
(`G:\내 드라이브\Claude outputs\FOUNDATION_00N_*`). Documents are Korean (`NOUS_JEPA_R00N_0x_*_KO.md`).

## Commands

There is no build step, test suite or linter. Experiments are pure numpy/torch CPU code (Python 3.13). Run them from `code/`
in Git Bash:

```bash
cd code
export PYTHONUTF8=1 R007_RUNS="$(cygpath -m ../runs_r007)"   # runs root (R006_RUNS for R006, ...)
python scripts_r007/run_jobs.py e4 --workers 8                # run experiment exp_e4.py; finished jobs are skipped
python scripts_r007/run_jobs.py e4 --only chain_957801 --limit 2   # a subset (substring filter on job id)
python scripts_r007/diag_e4.py 957111 knowledge 40            # one P1 diagnostic life, prints rounds/admissions
python scripts_r006/analyze_r006.py && python scripts_r006/build_verdicts_r006.py && python scripts_r006/tables_r006.py
python scripts_r006/package_r006.py OUT                       # evidence package; refuses an existing OUT
```

- `run_jobs.py EXP` imports `scripts_r00N/exp_<EXP>.py`, which exposes `jobs()` (list of dicts with `id`, `root` seed,
  optional `cost`) and `run(job) -> dict`. Each job writes `runs_r00N/<EXP>/<id>.json` atomically (failures as
  `<id>.FAILED.json`, never deleted); the parent writes `runs_r00N/EXECUTION_STATE.json`. Raw runs are gitignored and
  archived as `R00N_runs.zip` on Drive.
- BLAS/torch threads are pinned to 1 per worker; parallelism comes from `--workers`.
- `RUN_META` stores a sha256 of every package the jobs import (`kcd/common7.py: PKGS`), so results can be tied to code.

## Architecture

Packages under `code/` build on each other study by study. A newer study imports the older packages and does not edit them:

- `loom0/` (R003): `World` base class and synthetic worlds (`envs.py`), `collect_episode`, eval sets.
- `kcloom/` (R005): KC-LOOM. `KnowledgeCore` (`knowledge.py`) runs a grammar of coordinates → an FWL one-step residual
  screen → a prequential `Ledger` (`ledger.py`: SHADOW/DEFER/LIVE/CERTIFIED/RETIRED). `OperatorStats` is the closed-form
  operator posterior. `common.py` has `paired_log_ratio`, `run_meta`, `jdump`/`jload`.
- `hcd/` (R006): KC-LOOM-P + HCD. Expert classes and `rollout`/`windows` (`experts.py`), `PrequentialPool`/`Mixer`
  (`pool.py`), contexts, switching modes, active inquiry, the functional reuse prior, composition, worlds.
- `kcd/` (R007): KC-LOOM-D. Expression-tree coordinates and generators in `trees.py` (enum / random / *_resid /
  knowledge). `TKnowledgeCore` (`kcore.py`) adds lineage (parents, gen) on top of `KnowledgeCore`.
- `scripts_r00N/`: one directory per study. It holds `make_registry.py`, `p0_*` checks, `exp_*.py` experiments, analysis,
  verdict building and packaging.
- `registry_r00N/`: pre-registered seed allocations, gradient-path registration, execution contract and authority
  snapshot. Registry files are never overwritten. Corrections go into a new `*_ERRATUM.json`, and design changes into
  a commit-timed `R00N_DESIGN_LOG.json`.

**Evaluator boundary:**
- Files named `worlds*.py` are EVALUATOR_ONLY. They hold hidden state, true structures and NMSE scoring.
- Core modules (`kcd/`, the Core parts of `kcloom/`/`hcd/`) never import them.
- Core-side metrics are prequential losses, recorded before each episode is used.

## Research rules (binding for every study)

- Do not change existing official models, protected seeds, frozen code, official verdicts, official registries or
  official branches. Do not merge into an official branch.
- Confirmatory experiments and integration or merging into official models are outside the approved scope.
- Use only newly allocated DEV seeds, after a collision check (R007: 957001–959999; see `registry_r007/`).
- Pre-register gradient ownership, the compute budget and the execution contract before running.
- Never use evaluator answers, hidden states or future evaluation results directly as a reward signal.
- Keep every result and every failure; write new run directories instead of overwriting.
- Provenance labels: HUMAN_SPECIFIED_PRIOR / EXTERNAL_RESEARCH_AGENT / CORE_GENERATED / EVALUATOR_ONLY.
  Independent-prototype CORE_GENERATED is not official ProtoMind Core.
- Statistics:
  - The unit is an independent root or lifeline.
  - Compare with the per-unit log ratio and a 95% t-interval.
  - Labels: SUPPORT / SUPERIOR_SMALL / NONINFERIOR / INFERIOR / UNRESOLVED.
- Do not claim active inquiry where the environment does not allow action choice.
- Do not stop at planning: implement and run the experiments. Avoid overly defensive research.
- Save to Git and Drive as work progresses, not at the end. A Git bundle must state whether it restores on its own
  or which earlier bundles it needs (range chain R004→R005→R006→R007).
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Token and context efficiency

* Minimize redundant reasoning, file reads, tool calls, and repeated verification.
* Read only relevant files, functions, and line ranges.
* Do not reread unchanged files unless necessary.
* Store raw experiment logs on disk. Load only relevant metrics, errors, and summaries into context.
* Batch independent operations and parallelize when safe.
* Use deterministic scripts instead of LLM calls for routine execution, testing, and validation.
* After three unsuccessful repair attempts, reassess the root cause rather than repeating similar modifications.
* Maintain a concise, persistent checkpoint containing research state, decisions, hypotheses, experimental results, and next actions.
* Avoid unnecessary progress narration and repetitive explanations.
* Compact context when accumulated history becomes redundant.
* Preserve scientific rigor, mathematical correctness, research autonomy, and experimental validity.
* Never sacrifice research quality solely to reduce token consumption.

How these fit the research rules:
- **Checkpoint:** use the study's `R00N_EXECUTION_STATE.json` and `R00N_RESUME_HANDOFF_KO.md`, updated continuously.
  Don't create a separate file.
- **Raw logs:** raw logs go in `runs_r00N/` and the queue logs. Read summaries through `jq` or short scripts, never whole
  run JSONs.
- **Verification that stays:** cutting "repeated verification" never removes integrity checks. These remain mandatory:
  - seed collision checks
  - sha256 manifests
  - verifying the Drive upload and GitHub push
  - P0 machine checks

  Run them as deterministic scripts and report only pass/fail and counts.
- **Repeated failures:** after three failed repair attempts, write the root-cause reassessment into the study's failure
  log or design log. A failure is a result to keep.
