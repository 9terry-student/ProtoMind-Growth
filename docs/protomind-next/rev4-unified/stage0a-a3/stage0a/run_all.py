"""Fresh-run, fail-closed Stage 0a runner for CPU FP64."""
import argparse
import importlib.metadata
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .common import K_NODES, K_CHECK, ROOTS, jdump, sha_file
from .integrity import manifest_source, read_json, require

NOT_EXECUTED = "STAGE0A_NOT_EXECUTED"
HOLD = "STAGE0A_ENGINEERING_HOLD"
FAIL = "STAGE0A_SCIENTIFIC_FAIL"
PASS = "STAGE0A_PASS"
THREAD_ENV = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
RAW_NAME = "PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip"


class ChildFailure(RuntimeError):
    def __init__(self, step, codes):
        super().__init__(f"{step}: child exit codes {codes}")
        self.exit_code = next((code if code > 0 else 128 - code for code in codes if code), 1)


def run_steps(work, steps, name, commands):
    start = time.monotonic()
    codes = []
    with ExitStack() as logs:
        processes = []
        try:
            for n, argv in enumerate(commands):
                log = logs.enter_context((work / f"{name}_{n}.log").open("w", encoding="utf-8"))
                cmd = [str(arg) for arg in argv]
                log.write(f"$ {cmd!r}\n")
                log.flush()
                processes.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                   env={**os.environ, **THREAD_ENV}))
            codes = [child.wait() for child in processes]
        finally:
            for child in processes:
                if child.poll() is None:
                    child.terminate()
            for child in processes:
                child.wait()
            codes = [child.returncode for child in processes]
            steps[name] = dict(expected_children=len(commands), returncodes=codes, seconds=time.monotonic() - start)
            jdump(work / "steps.json", steps)
    if len(codes) != len(commands) or any(codes):
        raise ChildFailure(name, codes)


def archive(work):
    excluded = {RAW_NAME, "R006_STAGE0A_A3_RESULTS.zip", "RESULTS_MANIFEST.json"}
    files = sorted(p for p in work.rglob("*") if p.is_file() and p.name not in excluded
                   and p.relative_to(work).parts[0] != "source")
    manifest = {p.relative_to(work).as_posix(): dict(bytes=p.stat().st_size, sha256=sha_file(p)) for p in files}
    man = work / "RESULTS_MANIFEST.json"
    jdump(man, manifest)
    out = work / "R006_STAGE0A_A3_RESULTS.zip"
    with ZipFile(out, "w", ZIP_DEFLATED) as file:
        for path in [*files, man]:
            file.write(path, path.relative_to(work).as_posix())
    return out


def attempt(base, operation):
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="R006_STAGE0A_A3_", dir=base)).resolve()
    verdict_path = work / "STAGE0A_STATUS.json"
    result = dict(status=NOT_EXECUTED, full_scientific_verdict=False, run=work.name, optimizer_steps=0)
    jdump(verdict_path, result)
    steps = {}
    code = 0
    try:
        result.update(operation(work, steps))
    except (Exception, KeyboardInterrupt) as error:
        code = getattr(error, "exit_code", 130 if isinstance(error, KeyboardInterrupt) else 1)
        result.update(status=HOLD, STAGE0A_PASS=False, full_scientific_verdict=False,
                      failure_type=type(error).__name__, failure=str(error), exit_code=code)
        (work / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        jdump(work / "steps.json", steps)
        jdump(verdict_path, result)
        out = archive(work)
        print(result["status"], out, sha_file(out), flush=True)
    return code, result, work


def execute(args, work, steps):
    py = [sys.executable, "-B", "-m"]
    raw_args = ["--raw", args.raw.resolve()] if args.raw else [
        "--parts", args.parts.resolve(), "--assemble-to", work / RAW_NAME]
    source_out, verify_path = work / "source", work / "verify.json"
    source = manifest_source()
    run_steps(work, steps, "verify", [[*py, "stage0a.verify", *raw_args, "--source-out", source_out, "--out", verify_path]])
    verified = read_json(verify_path)
    require(verified["passed"] is True, "raw verification failed")
    runtime = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "torch")}
    runtime.update(python=sys.version, executable=sys.executable, system=platform.platform(), cpu=platform.processor(),
                   machine=platform.machine(), torch_device="cpu", tensor_dtype="float64", threads=THREAD_ENV,
                   torch_num_threads=1, torch_num_interop_threads=1, deterministic_torch_algorithms=True)
    raw, context_path = Path(verified["raw_path"]), work / "run_context.json"
    jdump(context_path, dict(run=work.name, a3_source=source, verified_input=verified, environment=runtime,
                             procs=args.procs, milestone="off", canary_only=args.canary_only))
    run_steps(work, steps, "selftest", [[*py, "stage0a.selftest", "--source", source_out, "--out", work / "selftest.json"]])
    require(read_json(work / "selftest.json")["all_passed"] is True, "A2 selftest failed")
    pred, tgt = work / "pred", work / "tgt"
    worker = ["--raw", raw, "--source", source_out, "--context", context_path]

    def predictions(k, roots, shards):
        return [[*py, "stage0a.predict", *worker, "--out", pred, "--K", k, "--roots", roots,
                 "--shard", i, "--shards", shards] for i in range(shards)]

    def targets(k, roots):
        return [*py, "stage0a.targets_run", *worker, "--out", tgt, "--K", k, "--roots", roots]

    def meta(scope, name):
        return [*py, "stage0a.collect_meta", "--pred", pred, "--tgt", tgt, "--context", context_path,
                "--scope", scope, "--out", work / name]

    anchor = str(ROOTS[0])
    shards = min(args.procs, 2)
    for k in (K_NODES, K_CHECK):
        run_steps(work, steps, f"canary_predict_K{k}", predictions(k, anchor, shards))
        run_steps(work, steps, f"canary_targets_K{k}", [targets(k, anchor)])
    run_steps(work, steps, "canary_gate", [meta("canary", "canary_meta.json")])
    canary = read_json(work / "canary_meta.json")
    require(canary["engineering_passed"] is True, "canary integrity failed")
    if args.canary_only:
        return dict(status=NOT_EXECUTED, canary_passed=True, reason="canary-only mode")
    other_roots = ",".join(map(str, ROOTS[1:]))
    run_steps(work, steps, "remaining_predictions", predictions(K_NODES, other_roots, args.procs))
    run_steps(work, steps, "remaining_targets", [targets(K_NODES, other_roots)])
    run_steps(work, steps, "full_integrity", [meta("full", "meta.json")])
    full = read_json(work / "meta.json")
    require(all(full["artifact_hashes"].get(name) == hashes for name, hashes in canary["artifact_hashes"].items()),
            "canary bytes changed during full run")
    verdict_path = work / "STAGE0A_VERDICT.json"
    run_steps(work, steps, "analyze", [[*py, "stage0a.analyze", "--pred", pred, "--tgt", tgt,
                                       "--meta", work / "meta.json", "--out", verdict_path]])
    verdict = read_json(verdict_path)
    status = verdict["status"]
    require(status in {PASS, FAIL} and verdict["STAGE0A_PASS"] is (status == PASS), "invalid scientific verdict")
    return dict(status=status, STAGE0A_PASS=status == PASS, canary_passed=True, full_scientific_verdict=True,
                verdict_sha256=sha_file(verdict_path))


def main():
    ap = argparse.ArgumentParser()
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--raw", type=Path)
    inputs.add_argument("--parts", type=Path)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--procs", type=int, choices=range(1, 15), default=4)
    ap.add_argument("--milestone", choices=("off",), default="off")
    ap.add_argument("--canary-only", action="store_true")
    args = ap.parse_args()
    code, _, _ = attempt(args.work.resolve(), lambda work, steps: execute(args, work, steps))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
