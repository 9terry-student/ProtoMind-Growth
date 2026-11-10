"""Confirmation command for four environments and registered independent seed pairs."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .experiment import Config, SEEDS, confirm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--environment", nargs="+", choices=("E0","E1","E2","E3"), default=("E0","E1","E2","E3"))
    parser.add_argument("--seed-index", nargs="+", type=int, choices=range(len(SEEDS)), default=range(len(SEEDS)))
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for index in args.seed_index:
        for kind in args.environment:
            config = Config(kind, *SEEDS[index], args.cycles)
            folder = args.out/config.name
            if args.resume and args.stop_at is None and (folder/"result.json").exists():
                continue
            result = confirm(config, folder, args.device,
                             args.resume and (folder/"checkpoint.pt").exists(), args.stop_at)
            print(config.name, "complete" if result else "checkpointed", flush=True)


if __name__ == "__main__":
    main()
