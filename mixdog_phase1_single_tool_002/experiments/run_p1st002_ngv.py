"""Run P1ST-002 NGV from the repository root with explicit registered roots."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for _variable in THREAD_ENV:
    os.environ[_variable] = "1"

from mixdog_phase1_single_tool_002.core.lc_jepa import LEARNER_FIXED_SEED_P1ST002
from mixdog_phase1_single_tool_002.eval import ngv_eval, p1st002_worlds

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent
RESULTS = PACKAGE / "results"
REGISTRY = PACKAGE / "records" / "SEED_REGISTRY.json"
FROZEN_PACKAGE = "mixdog_phase1_single_tool"
FROZEN_BASE_COMMIT = "234d1f50412973fd51d59efcd1d30e8ecdc6dee7"
FROZEN_DEPENDENCIES = (
    "core/co_jepa_acor.py", "core/types.py", "eval/metrics.py", "eval/scalar_worlds.py", "eval/baselines_nongrad.py",
)
SCHEMA_VERSION = 2


def _registered_roots(mode: str, roots: list[int]) -> None:
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate roots are not allowed")
    dev_roots = ngv_eval.dev_reporting_roots()
    if mode == "dev":
        if tuple(roots) != dev_roots:
            raise ValueError(f"dev mode requires exactly roots {dev_roots[0]}..{dev_roots[-1]} in order")
        return
    if set(roots) & set(dev_roots):
        raise ValueError("smoke mode must not use DEV reporting roots")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    ranges = registry["p1st002_non_reporting_ranges"]
    spans = [tuple(map(int, ranges[label].split("-")))
             for label in ("nongrad_competing_design_validation", "forensics_and_math_counterexample_probes")]
    smoke_root = int(registry["p1st002_ngv_reporting"]["smoke_root_non_reporting"])
    if any(root != smoke_root and not any(lo <= root <= hi for lo, hi in spans) for root in roots):
        raise ValueError("smoke roots must belong to the registered non-reporting ranges")


def _require_frozen_tree() -> None:
    """DEV runs only from a committed tree; results/ may hold earlier outputs."""
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=REPO, text=True)
    dirty = [line for line in status.splitlines() if not line[3:].startswith(f"{PACKAGE.name}/results/")]
    if dirty:
        raise ValueError(f"DEV requires a committed tree; uncommitted paths: {dirty[:5]}")
    frozen = subprocess.run(["git", "diff", "--quiet", FROZEN_BASE_COMMIT, "--", FROZEN_PACKAGE], cwd=REPO)
    if frozen.returncode != 0:
        raise ValueError(f"{FROZEN_PACKAGE}/ differs from {FROZEN_BASE_COMMIT}")


def _run_metadata(mode: str, roots: list[int]) -> dict:
    import numpy
    import scipy

    source_paths = sorted(
        [p for sub in ("core", "eval", "experiments") for p in (PACKAGE / sub).glob("*.py")]
        + [REPO / FROZEN_PACKAGE / rel for rel in FROZEN_DEPENDENCIES]
        + [REGISTRY, PACKAGE / "docs" / "03_P1ST002_NGV_PREREGISTRATION_KO.md"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "roots": roots,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "versions": {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__},
        "source_sha256": {p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        "learner_seed": LEARNER_FIXED_SEED_P1ST002,
        "bootstrap_seed": ngv_eval.BOOTSTRAP_SEED,
        "bootstrap_resamples": ngv_eval.N_BOOT,
        "thread_env": dict.fromkeys(THREAD_ENV, "1"),
        "gradient_steps": 0,
    }


def _publish(path: Path, payload: dict) -> None:
    # Publishing a complete inode with an exclusive link preserves checkpoints across interruption.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "dev"), required=True)
    parser.add_argument("--roots", type=int, nargs="+", required=True)
    parser.add_argument("--out", help="JSON filename under the package results/ directory")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed per-root checkpoints")
    args = parser.parse_args()
    try:
        _registered_roots(args.mode, args.roots)
        if args.mode == "dev":
            _require_frozen_tree()
    except ValueError as exc:
        parser.error(str(exc))
    if args.mode == "dev":
        if args.out:
            parser.error("dev mode uses the fixed output name")
        if not args.resume and any(RESULTS.glob("p1st002_ngv_dev_*")):
            parser.error("A DEV run already exists; the registered DEV roots run exactly once")
    filename = args.out or f"p1st002_ngv_{args.mode}_{args.roots[0]}-{args.roots[-1]}.json"
    if Path(filename).name != filename or Path(filename).suffix != ".json" or ":" in filename:
        parser.error("--out must be a .json filename under results/")
    out = RESULTS / filename
    if out.exists():
        parser.error(f"Refusing to overwrite {out}")
    checkpoint_dir = out.with_suffix(".checkpoints")
    manifest = checkpoint_dir / "run.json"
    metadata = _run_metadata(args.mode, args.roots)
    if args.resume:
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != metadata:
            parser.error("Resume requires a matching run manifest, source hashes and git HEAD")
    else:
        if checkpoint_dir.exists():
            parser.error(f"Refusing to overwrite {checkpoint_dir}; use --resume to continue")
        checkpoint_dir.mkdir()
        _publish(manifest, metadata)

    roots = []
    for root in args.roots:
        checkpoint = checkpoint_dir / f"{root}.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved["root"] != root or tuple(saved["worlds"]) != p1st002_worlds.WORLD_KEYS:
                parser.error(f"Invalid root checkpoint: {checkpoint}")
        else:
            saved = ngv_eval.evaluate_root(root)
            _publish(checkpoint, saved)
        roots.append(saved)
        print(f"{root}: {saved['wall_seconds']:.2f} wall s, {saved['cpu_seconds']:.2f} CPU s", flush=True)

    payload = {
        "run": metadata, "roots": roots,
        "wall_seconds": sum(root["wall_seconds"] for root in roots),
        "cpu_hours": sum(root["cpu_seconds"] for root in roots) / 3600,
    }
    payload["summary"] = ngv_eval.summarize_results(payload)
    payload["adjudication"] = ngv_eval.adjudicate(payload)
    _publish(out, payload)
    print(out)


if __name__ == "__main__":
    main()
