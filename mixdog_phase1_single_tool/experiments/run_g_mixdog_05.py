"""Phase 1B Neural CO-JEPA (G-MIXDOG-05) Runner — LOCKED / ZERO STEPS EXECUTED.

Supports only `--check-lock` and `--dry-run` (zero backward passes, zero optimizer steps).
Refuses any execution attempt while GRADIENT_LOCK_G_MIXDOG_05 is active.
"""

from __future__ import annotations

import argparse
import json
import torch

from mixdog_phase1_single_tool.core.neural_co_jepa_g5 import (
    EXECUTED_GRADIENT_STEPS_G_MIXDOG_05,
    GRADIENT_LOCK_G_MIXDOG_05,
    NeuralCOJEPAConfig,
    NeuralCOJEPAG5,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="G-MIXDOG-05 locked runner")
    parser.add_argument("--check-lock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.execute:
        raise PermissionError(
            "G-MIXDOG-05 execution is FORBIDDEN without explicit user approval. "
            "Executed gradient steps remain 0."
        )

    status = {
        "path_id": "G-MIXDOG-05",
        "lock_enforced": GRADIENT_LOCK_G_MIXDOG_05,
        "executed_gradient_steps": EXECUTED_GRADIENT_STEPS_G_MIXDOG_05,
        "approval_state": "PROPOSED_PENDING_PHASE1A_EVIDENCE_AND_USER_APPROVAL",
    }

    if args.dry_run:
        cfg = NeuralCOJEPAConfig(obs_dim=10, n_actions=6)
        model = NeuralCOJEPAG5(cfg)
        g = torch.Generator().manual_seed(1102025)
        x0 = torch.randn(32, 10, generator=g)
        x1 = torch.randn(32, 10, generator=g)
        x2 = torch.randn(32, 10, generator=g)
        a0 = torch.randint(0, 6, (32,), generator=g)
        a1 = torch.randint(0, 6, (32,), generator=g)
        res = model.compute_loss_dry_run(x0, a0, x1, a1, x2)
        status["dry_run_loss"] = {k: float(v.item()) for k, v in res.items()}

    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
