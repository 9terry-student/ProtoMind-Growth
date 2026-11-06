"""Run the fixed confirmation matrix, with separate process resume support."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .experiment import Config, SEEDS, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--environment", nargs="+", choices=("E0","E1","E2","E3"),
                        default=("E0","E1","E2","E3"))
    parser.add_argument("--seed-index", nargs="+", type=int, choices=range(len(SEEDS)), default=range(len(SEEDS)))
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shadow", action="store_true")
    args = parser.parse_args()
    for index in args.seed_index:
        for environment in args.environment:
            model_seed, env_seed = (111+index, 9101+index) if args.pilot else SEEDS[index]
            config = Config(environment, model_seed, env_seed, args.cycles, shadow=args.shadow)
            folder = args.out/config.name
            if args.resume and (folder/"result.json").is_file():
                continue
            completed = run(config, folder, args.device, args.resume and (folder/"checkpoint.pt").exists(),
                            args.stop_at)
            print(config.name, "complete" if completed else "checkpointed", flush=True)


if __name__=="__main__":
    main()
