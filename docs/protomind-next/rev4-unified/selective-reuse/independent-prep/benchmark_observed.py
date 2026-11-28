"""One observed W1 job, with its same 32 probes viewed four times for CPU sizing."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
from zipfile import ZipFile

from archive_delta import R41


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("r41", "r41_source", "level_source"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.r41.open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != R41:
            parser.error("wrong observed R4-1 archive")
    sys.path[:0] = [str(args.r41_source), str(args.level_source / "a3"), str(args.level_source)]
    import torch
    import unified
    import eval_r41
    from r006lvl import levels

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    original = levels.load

    def repeats(archive, name):
        value = original(archive, name)
        if name.startswith("eval_data/"):
            return {"S": value["S"], "Q": value["Q"].repeat(1, 1, 4, 1, 1),
                    "A": value["A"].repeat(1, 1, 4)}
        if name.endswith("/w80_raw.pt"):
            return {"raw": value["raw"].repeat(1, 1, 1, 4, 1)}
        return value

    levels.load = repeats
    elapsed, cpu = perf_counter(), process_time()
    try:
        with ZipFile(args.r41) as archive, torch.no_grad():
            data, checks = levels.run_job(archive, unified, eval_r41, "W1", 276008, 32, False)
    finally:
        levels.load = original
    print(json.dumps({"torch": torch.__version__, "unique_facts_used": 3 * 16 * 32,
                      "new_facts": 0, "probe_views": 128, "cpu_seconds": process_time() - cpu,
                      "wall_seconds": perf_counter() - elapsed, "candidate_node_shape": list(data["lev_k2_nodes"].shape),
                      "level_output_bytes": sum(v.nbytes for v in data.values()), "candidates_include_K2Only": True,
                      "identity_alt_maxabs": max(r["maxabs"] for r in checks["identity_alt"])}, indent=2))


if __name__ == "__main__":
    main()
