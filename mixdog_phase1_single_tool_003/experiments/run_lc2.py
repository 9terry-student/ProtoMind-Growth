"""Run registered LC2 modes with freeze and checkpoint enforcement."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time
from traceback import format_exc

THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for variable in THREAD_ENV:
    os.environ[variable] = "1"

import numpy
import scipy

from mixdog_phase1_single_tool_002.eval.ngv_eval import json_compatible
from mixdog_phase1_single_tool_002.experiments.run_p1st002_ngv import FROZEN_DEPENDENCIES, _publish
from mixdog_phase1_single_tool_003.core.lc2 import BOOTSTRAP_SEED, LEARNER_SEED, LC2Config, PENALTIES
from mixdog_phase1_single_tool_003.eval.lc2_eval import (
    FACTORIES, FIX_ROUND_ARMS, N_BOOT, _evaluate_arm, _world_record, evaluate_root, summarize_results,
)
from mixdog_phase1_single_tool_003.eval.lc2_worlds import CONFIRMATION_WORLD, WORLD_KEYS, build_world_bundle
from mixdog_phase1_single_tool_003.experiments.lc2_verdicts import DEV_ROOTS, SMOKE_ROOT, adjudicate, descriptive_tables

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent
RESULTS = PACKAGE / "results"
REGISTRY = PACKAGE / "records" / "SEED_REGISTRY.json"
SPEC = PACKAGE / "docs" / "01_LC2_V2_PROFILE_CLAIMS_AND_STRUCTURE_KO.md"
PREREG = PACKAGE / "docs" / "03_LC2_PREREGISTRATION_KO.md"
RANGES = {"forensics": "forensics_and_math_counterexample_probes", "devtune": "lc2_design_validation_devtune"}
FROZEN_MODES = {"smoke": (SMOKE_ROOT,), "dev": DEV_ROOTS}
FROZEN_OUTPUTS = {mode: f"lc2_{mode}_report.json" for mode in FROZEN_MODES}
FROZEN_WORLDS = (*WORLD_KEYS, CONFIRMATION_WORLD)
FROZEN_ARMS = ("LC2", "LC_P1ST002", "LC2_CLOSED", "B2", "ACOR_V3", "DIRECT_KERNEL")
ACTIVATION_FLAG = "lc2_reporting_activated"
CPU_LIMIT_SECONDS = 0.90 * 3600


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True, encoding="utf-8").strip()


def _enabled(reg):
    return reg["p1st003_reserved_reporting"].get(ACTIVATION_FLAG) is True


def _require_frozen_tree(reg):
    if not _enabled(reg):
        raise ValueError(f"Freeze commit must set p1st003_reserved_reporting.{ACTIVATION_FLAG} to true")
    head = _git("rev-parse", "HEAD")
    pkg = PACKAGE.relative_to(REPO).as_posix()
    allowed = [f"{pkg}/results/{name}" for name in FROZEN_OUTPUTS.values()]
    checkdirs = [p.removesuffix(".json")+".checkpoints/" for p in allowed]
    dirty = []
    for entry in _git("status", "--porcelain=1", "-z", "--untracked-files=all", "--", pkg).split("\0"):
        if entry and not (entry.startswith("?? ") and (entry[3:] in allowed or
                                                        any(entry[3:].startswith(p) for p in checkdirs))):
            dirty.append(entry)
    if dirty:
        raise ValueError(f"Frozen modes require a clean package at HEAD: {dirty[:5]}")
    reg_rel = REGISTRY.relative_to(REPO).as_posix()
    if not _enabled(json.loads(_git("show", f"{head}:{reg_rel}"))):
        raise ValueError("LC2 activation must be committed at HEAD")
    parents = _git("rev-list", "--parents", "-n", "1", head).split()[1:]
    for parent in parents:
        if _git("ls-tree", parent, "--", reg_rel) and _enabled(json.loads(_git("show", f"{parent}:{reg_rel}"))):
            raise ValueError("HEAD must be the freeze commit that activates LC2, not a descendant")
    return head


def registered_roots(mode, roots):
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if mode in FROZEN_MODES:
        reserved = registry["p1st003_reserved_reporting"]
        lo, hi = map(int, reserved["lc2_dev_reporting_roots"].split("-"))
        actual = tuple(range(lo, hi+1)) if mode == "dev" else (reserved["lc2_smoke_root_non_reporting"],)
        if tuple(roots) != actual or actual != FROZEN_MODES[mode]:
            raise ValueError(f"{mode} requires exactly the preregistered roots in order")
        return
    if mode not in RANGES:
        raise ValueError(f"Unknown LC2 mode: {mode}")
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("Supply nonempty, distinct roots")
    lo, hi = map(int, registry["p1st003_non_reporting_ranges"][RANGES[mode]].split("-"))
    if mode == "devtune":
        lo = 2300204
    if any(not lo <= root <= hi for root in roots):
        raise ValueError(f"{mode} requires roots in {lo}..{hi}; reporting roots are prohibited")


def run_metadata(mode, roots, *, probe=None, fix_round=False):
    registered_roots(mode, roots)
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    reporting = mode in FROZEN_MODES
    if reporting and fix_round:
        raise ValueError("Fix-round arms are not allowed in frozen modes")
    head = _require_frozen_tree(reg) if reporting else _git("rev-parse", "HEAD")
    frozen = reg["frozen_dependencies"]
    for package, commit in frozen.items():
        subprocess.run(["git", "diff", "--quiet", commit, "--", package], cwd=REPO, check=True)
    frozen2 = ("core/lc_jepa.py", "eval/ngv_eval.py", "eval/p1st002_worlds.py", "experiments/run_p1st002_ngv.py")
    sources = [REGISTRY, SPEC, Path(__file__), PACKAGE / "core" / "lc2.py",
               PACKAGE / "eval" / "lc2_worlds.py", PACKAGE / "eval" / "lc2_eval.py"]
    if reporting:
        sources.extend((PREREG, PACKAGE / "experiments" / "lc2_verdicts.py"))
    sources.extend(REPO / package / rel for package, files in zip(frozen, (FROZEN_DEPENDENCIES, frozen2), strict=True)
                   for rel in files)
    if probe:
        sources.append(PACKAGE / "experiments" / probe)
    return {
        "schema_version": 5, "mode": mode, "reporting_status": "REPORTING_DEV" if mode == "dev" else "NON_REPORTING",
        "roots": list(roots), "git_head": head,
        "frozen_dependencies": frozen,
        "versions": {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__},
        "source_sha256": {p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
        "learner_seed": LEARNER_SEED, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": N_BOOT,
        "thread_env": dict.fromkeys(THREAD_ENV, "1"), "gradient_steps": 0,
        "origin": {"architecture": "EXTERNAL_RESEARCH_AGENT", "priors": "HUMAN_SPECIFIED_PRIOR",
                   "fit": "CORE_GENERATED", "scoring": "EVALUATOR_ONLY"},
        "decision_layer": "LC2_V2_ANCHORED", "prediction_penalties": list(PENALTIES),
        "lc2_config": json_compatible(asdict(LC2Config())),
        "outer_episode_split": [0.60, 0.20, 0.20],
        "worlds": list(FROZEN_WORLDS) if reporting else list(WORLD_KEYS) if mode == "devtune" else None,
        "arms": list(FROZEN_ARMS) if reporting else list(FIX_ROUND_ARMS if fix_round else FACTORIES)
                if mode == "devtune" else None,
        "compare_postdecision_refit": fix_round,
    }


def output_path(filename, *, mode):
    if Path(filename).name != filename or ":" in filename or "\\" in filename or "/" in filename:
        raise ValueError("Output must be a filename under results/")
    if mode == "devtune" and filename.startswith("lc2_devtune_") and filename.endswith(".json"):
        return RESULTS / filename
    if mode == "forensics" and filename.startswith("f1") and filename.endswith("_nonreporting.json"):
        return RESULTS / filename
    if mode in FROZEN_MODES and filename == FROZEN_OUTPUTS[mode]:
        return RESULTS / filename
    raise ValueError(f"Output filename is outside the {mode} namespace")


def _validate_checkpoint(row, root, arms):
    if row["root"] != root or tuple(row["worlds"]) != WORLD_KEYS or any(
        tuple(w["arms"]) != tuple(arms) for w in row["worlds"].values()
    ):
        raise ValueError(f"Invalid checkpoint for root {root}")


def _prepare(out, metadata, resume):
    if out.exists():
        raise ValueError(f"Refusing to overwrite {out}")
    checkdir = out.with_suffix(".checkpoints")
    manifest = checkdir / "run.json"
    if resume:
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Resume requires a matching manifest, source hashes and git HEAD")
    else:
        checkdir.mkdir(parents=True)
        _publish(manifest, metadata)
    return checkdir


@contextmanager
def _run_lock(checkdir):
    with (checkdir / "run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("A frozen LC2 run already holds this checkpoint lock") from exc
        yield


def _collect_frozen(metadata, directory, evaluate, *, cpu_limit=CPU_LIMIT_SECONDS, clock=process_time):
    roots, worlds, arms = (metadata[k] for k in ("roots", "worlds", "arms"))
    plan = {(root, world, arm): directory / f"{root}-{i:02}-{j}.json"
            for root in roots for i, world in enumerate(worlds) for j, arm in enumerate(arms)}
    events = {}
    for slot, path in plan.items():
        if path.exists():
            event = json.loads(path.read_text(encoding="utf-8"))
            if event["slot"] != list(slot):
                raise ValueError(f"Mismatched arm checkpoint: {path}")
            events[slot] = event
    interrupted_events = [json.loads(p.read_text(encoding="utf-8")) for p in directory.glob("*.interrupted*.json")]
    interruptions = Counter(tuple(e["slot"]) for e in interrupted_events)
    attempts = Counter(p.stem for p in directory.glob("*.started*"))
    unmetered = {}
    for slot, path in plan.items():
        count = attempts[path.stem] - interruptions[slot] - (slot in events)
        if count > 0:
            unmetered[slot] = count
    charged = {slot: count * events[slot]["cpu_seconds"] for slot, count in unmetered.items() if slot in events}
    prior_cpu = sum(e["cpu_seconds"] for e in events.values()) + sum(e["cpu_seconds"] for e in interrupted_events)
    start = last = clock()
    stop = "COMPLETE"
    for slot, path in plan.items():
        if slot in events:
            continue
        if prior_cpu+sum(charged.values())+clock()-start >= cpu_limit:
            stop = "CPU_LIMIT"
            break
        begin_wall = perf_counter()
        attempt = attempts[path.stem]
        _publish(path.with_suffix(f".started{attempt}" if attempt else ".started"), {"slot": list(slot)})
        event = {"slot": list(slot)}
        try:
            event["world"] = evaluate(*slot)
        except KeyboardInterrupt:
            event.update(cpu_seconds=clock()-last, wall_seconds=perf_counter()-begin_wall)
            _publish(path.with_suffix(f".interrupted{attempt}.json"), event)
            interrupted_events.append(event)
            stop = "INTERRUPTED"
            break
        except Exception as exc:
            event["error"] = format_exc()
            print(f"{slot}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        now = clock()
        event.update(cpu_seconds=now-last, wall_seconds=perf_counter()-begin_wall)
        _publish(path, event)
        events[slot] = event
        last = now
        if slot in unmetered:
            charged[slot] = unmetered[slot] * event["cpu_seconds"]
    rows = {root: {"root": root, "worlds": {}, "failures": [], "cpu_seconds": 0.0, "wall_seconds": 0.0}
            for root in {slot[0] for slot in events} | {e["slot"][0] for e in interrupted_events}}
    for (root, world, arm), e in events.items():
        row = rows[root]
        row["cpu_seconds"] += e["cpu_seconds"] + charged.get((root, world, arm), 0.0)
        row["wall_seconds"] += e["wall_seconds"]
        if "error" in e:
            row["failures"].append({"world": world, "arm": arm, "traceback": e["error"]})
        else:
            record = e["world"]
            cell = row["worlds"].setdefault(world, {**record, "arms": {}})
            cell["arms"][arm] = record["arms"][arm]
    for e in interrupted_events:
        row = rows[e["slot"][0]]
        row["cpu_seconds"] += e["cpu_seconds"]
        row["wall_seconds"] += e["wall_seconds"]
    for row in rows.values():
        complete = all(len(row["worlds"].get(w, {}).get("arms", {})) == len(arms) for w in worlds)
        row["status"] = "FAILED" if row["failures"] else "COMPLETE" if complete else "PARTIAL"
    return {
        "run": metadata, "roots": [rows[r] for r in roots if r in rows], "stop_reason": stop,
        "unmetered_attempts": [list(slot) for slot, count in unmetered.items() for _ in range(count)],
        "unmetered_attempt_count": sum(unmetered.values()),
        "unmetered_cpu_seconds_charged": sum(charged.values()),
        "cpu_limit_seconds": cpu_limit,
        "cpu_hours": sum(r["cpu_seconds"] for r in rows.values())/3600,
        "wall_seconds": sum(r["wall_seconds"] for r in rows.values()),
    }


def _run_frozen(metadata, out, checkdir):
    last = None
    bundle = None

    def evaluate(root, world, arm):
        nonlocal last, bundle
        if last != (root, world):
            bundle = build_world_bundle(root, world)
            last = root, world
        return _world_record(bundle, {arm: _evaluate_arm(bundle, world, arm)})

    with _run_lock(checkdir):
        if out.exists():
            raise ValueError(f"Refusing to overwrite {out}")
        payload = _collect_frozen(metadata, checkdir, evaluate)
        payload["descriptive"] = descriptive_tables(payload)
        payload["verdicts"] = adjudicate(payload)
        path = (checkdir / f"interrupted-{len(payload['roots'])}-{payload['cpu_hours']:.12f}.json"
                if payload["stop_reason"] == "INTERRUPTED" else out)
        _publish(path, payload)
        print(f"{payload['stop_reason']}: {len(payload['roots'])} attempted roots, "
              f"{payload['cpu_hours']:.6f} CPU-h; {path}", flush=True)


def run(roots, out, *, resume, fix_round=False, mode="devtune"):
    if mode in FROZEN_MODES and out != output_path(FROZEN_OUTPUTS[mode], mode=mode):
        raise ValueError("Frozen modes use their single canonical result path")
    metadata = run_metadata(mode, roots, fix_round=fix_round)
    checkdir = _prepare(out, metadata, resume)
    if mode in FROZEN_MODES:
        _run_frozen(metadata, out, checkdir)
        return
    arms = metadata["arms"]
    rows = []
    for root in roots:
        checkpoint = checkdir / f"{root}.json"
        if checkpoint.exists():
            row = json.loads(checkpoint.read_text(encoding="utf-8"))
            _validate_checkpoint(row, root, arms)
        else:
            row = evaluate_root(root, arms, test_refit=fix_round)
            _publish(checkpoint, row)
        print(f"{root}: {row['cpu_seconds']:.2f} CPU s", flush=True)
        rows.append(row)
    _publish(out, {"run": metadata, "roots": rows, "summary": summarize_results(rows),
                   "wall_seconds": sum(r["wall_seconds"] for r in rows),
                   "cpu_hours": sum(r["cpu_seconds"] for r in rows)/3600})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("devtune", "smoke", "dev"), required=True)
    parser.add_argument("--roots", type=int, nargs="+", required=True)
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fix-round", action="store_true")
    args = parser.parse_args()
    label = "v2_fix" if args.fix_round else "v2"
    if args.mode in FROZEN_MODES and args.out:
        parser.error("Frozen modes use their single canonical result path")
    filename = FROZEN_OUTPUTS.get(args.mode) or args.out or f"lc2_devtune_{label}_{args.roots[0]}-{args.roots[-1]}.json"
    try:
        run(args.roots, output_path(filename, mode=args.mode), resume=args.resume, fix_round=args.fix_round, mode=args.mode)
    except (ValueError, FileExistsError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
