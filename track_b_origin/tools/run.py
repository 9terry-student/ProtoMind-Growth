"""Run a reproducible suite or a single arm."""
import argparse
import json
import os
from pathlib import Path
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from track_b_origin.baselines import ARMS
from track_b_origin.experiment import Config, execute
from track_b_origin.persistence import write_json


SEEDS = ((137, 2101), (271, 3301), (389, 4901))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--seed-index", type=int, nargs="+", default=range(3), choices=range(3))
    parser.add_argument("--environment", nargs="+", choices=["E0", "E1"], default=["E0", "E1"])
    parser.add_argument("--arm", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failures = []
    completed = []
    for index in args.seed_index:
        for kind in args.environment:
            for arm in args.arm:
                config = Config(kind, arm, *SEEDS[index], args.steps)
                folder = args.out/config.identifier
                try:
                    if args.resume and (folder/"result.json").exists():
                        result = json.loads((folder/"result.json").read_text(encoding="utf-8"))
                    else:
                        result = execute(config, folder, args.device,
                                         resume=args.resume and (folder/"checkpoint.pt").exists(),
                                         stop_at=args.stop_at)
                    if result:
                        completed.append(config.identifier)
                    print(config.identifier, "COMPLETE" if result else "CHECKPOINTED", flush=True)
                except Exception:
                    failures.append(config.identifier)
                    folder.mkdir(parents=True, exist_ok=True)
                    with (folder/"failures.log").open("a", encoding="utf-8") as stream:
                        stream.write(traceback.format_exc()+"\n")
                    print(config.identifier, "FAILED", flush=True)
    write_json(args.out/"suite_status.json", dict(completed=completed, failures=failures))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())

