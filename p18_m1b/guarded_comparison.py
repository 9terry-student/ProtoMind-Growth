"""Current guarded vs legacy budget comparison on two fresh development worlds."""
import os
from pathlib import Path
from hashlib import sha256
import traceback

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from threadpoolctl import threadpool_info, threadpool_limits

from p18_m1a.development import protected_seed_audit, write

from .current_budget import TOTAL_CAP, run


if __name__ == "__main__":
    out = Path("development-out/guarded-budget-v7")
    out.mkdir(exist_ok=False)
    tasks = [(18471000, "NO_SHIFT"), (18471100, "STEERABLE_PROXY")]
    ledger = {}
    with threadpool_limits(limits=1):
        write(out / "intent.json", {"stage": "DEVELOPMENT_ONLY", "tasks": tasks, "total_cap": TOTAL_CAP,
                                   "workers": 1, "threads": threadpool_info(),
                                   "seed_audit": protected_seed_audit({s for s, _ in tasks}),
                                   "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                                                     for p in Path(__file__).parent.glob("*.py")}})
        try:
            for i, (seed, regime) in enumerate(tasks):
                p = out / f"{i:03d}-{regime}-{seed}.json.gz"
                ledger[p.name] = write(p, run(seed, regime))
                print(p, flush=True)
        except BaseException:
            (out / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            write(out / "ledger.json", ledger)
