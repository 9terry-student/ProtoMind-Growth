"""Exploratory developmental test of certified lower-threshold goals."""
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

from p18_m1a.development import protected_seed_audit, write
from threadpoolctl import threadpool_limits

from .experiment import run


def main():
    folder = Path("dev-out/cross-goal")
    folder.mkdir(parents=True, exist_ok=False)
    panel = [(18526000, "NO_SHIFT"), (18526001, "SHIFT_AND_TO_XOR")]
    write(folder / "protocol.json", {
        "mode": "POST_PRIMARY_EXPLORATORY",
        "protocol": "Pattern of original and perturbed origins followed by exact return, same target and sign, 90 percent of original threshold on both returns",
        "panel": panel, "arms": ["M1D_FULL", "NO_EVIDENCE_REUSE", "NO_SCOPE_EXPANSION"],
        "seed_audit": protected_seed_audit({seed for seed, _ in panel}),
    })
    with threadpool_limits(1):
        for seed, regime in panel:
            write(folder / f"{seed}.json.gz", run(seed, regime, reuse_panel="weaker",
                  arms=("M1D_FULL", "NO_EVIDENCE_REUSE", "NO_SCOPE_EXPANSION")))


if __name__ == "__main__":
    main()
