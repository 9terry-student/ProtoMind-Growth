"""Run isolated Origin v0.2 arms and preserve failures for retry."""
import argparse
import os
from pathlib import Path
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from track_b_origin.persistence import write_json
from .experiment import ARMS, SEEDS, Config, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed-index", nargs="+", type=int, choices=range(3), default=list(range(3)))
    parser.add_argument("--environment", nargs="+", choices=["E0", "E1"], default=["E0", "E1"])
    parser.add_argument("--arm", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = {}
    for seed in args.seed_index:
        m, e = (53, 1007) if args.pilot else SEEDS[seed]
        for kind in args.environment:
            for arm in args.arm:
                config = Config(kind, arm, m, e, args.steps, "pilot" if args.pilot else "confirm")
                folder = args.out/config.name
                folder.mkdir(exist_ok=True)
                checkpoint, result = folder/"checkpoint.pt", folder/"result.json"
                try:
                    if args.resume and result.exists():
                        status = "ALREADY_COMPLETE"
                    else:
                        value = execute(config, folder, args.device,
                                        resume=args.resume and checkpoint.exists(), stop_at=args.stop_at)
                        status = "COMPLETE" if value else "INTERRUPTED"
                    cases[config.name] = status
                    print(config.name, status, flush=True)
                except Exception:
                    message = traceback.format_exc()
                    with (folder/"failure.log").open("a", encoding="utf-8") as log:
                        log.write(message)
                    print(message, flush=True)
                    cases[config.name] = "FAILED"
    name = "interruption_status.json" if args.stop_at else "suite_status.json"
    write_json(args.out/name, dict(device=args.device, stage="pilot" if args.pilot else "confirm", cases=cases))
    return int("FAILED" in cases.values())


if __name__ == "__main__":
    raise SystemExit(main())
