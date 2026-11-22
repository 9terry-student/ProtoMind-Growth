"""Complete the interrupted run using exactly its archived version and missing jobs."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"


def completed_prefix(folder, intent):
    files = {}
    for path in sorted(folder.glob("*.json.gz")):
        index = int(path.name.split("-")[0])
        content = path.read_bytes()
        row = json.loads(gzip.decompress(content))
        assert [row["seed"], row["regime"]] == intent["tasks"][index]
        assert len(row["arms"]) == 7 and all(len(x) == 2 for x in row["arms"].values())
        assert not index in files
        files[index] = {"file": path.name, "sha256": sha256(content).hexdigest()}
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    intent = json.loads((args.old / "intent.json").read_bytes())
    complete = completed_prefix(args.old, intent)
    for name, value in intent["source_sha256"].items():
        assert sha256((args.snapshot / name).read_bytes()).hexdigest() == value, name
    # A temporary import prefix uses a namespace package of the archived Python sources.
    prefix = args.new.parent / "frozen-v2-import"
    prefix.mkdir(exist_ok=False)
    package = prefix / "p18_m1b"
    package.mkdir()
    for name in intent["source_sha256"]:
        (package / name).write_bytes((args.snapshot / name).read_bytes())
    sys.path.insert(0, str(prefix.resolve()))
    del sys.modules["p18_m1b"]
    from p18_m1b.depth_runs import run_world
    from p18_m1a.development import write
    from threadpoolctl import threadpool_info, threadpool_limits

    args.new.mkdir(exist_ok=False)
    missing = [(i, task) for i, task in enumerate(intent["tasks"]) if i not in complete]
    ledger = {}
    with threadpool_limits(limits=1):
        write(args.new / "resume_intent.json", {"status": "CONTINUATION_OF_PARTIAL_RUN",
            "parent_intent_sha256": sha256((args.old / "intent.json").read_bytes()).hexdigest(),
            "prior_completed_files": complete, "resume_tasks": missing,
            "source_sha256": intent["source_sha256"], "workers": 1, "threads": threadpool_info()})
        try:
            for i, (seed, regime) in missing:
                wall, cpu = time.perf_counter(), time.process_time()
                row = run_world(seed, regime)
                row["wall_seconds"] = time.perf_counter() - wall
                row["cpu_seconds"] = time.process_time() - cpu
                path = args.new / f"{i:03d}-{regime}-{seed}.json.gz"
                ledger[path.name] = write(path, row)
                print(path, flush=True)
        except BaseException:
            (args.new / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            write(args.new / "ledger.json", ledger)


if __name__ == "__main__":
    main()
