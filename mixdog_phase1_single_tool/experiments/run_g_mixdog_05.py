"""Phase 1B Neural DEH-CO-JEPA (G-MIXDOG-05) Runner — LOCKED / ZERO STEPS EXECUTED.

Supports ONLY `--check-lock` and `--dry-run` (zero backward passes, zero optimizer steps).
Refuses any `--execute` attempt while core.neural_co_jepa_g5.GRADIENT_LOCK_G_MIXDOG_05 is active.
Sets torch.set_num_threads(1) to prevent OpenMP thread-spin inflation of CPU-hours on small MLPs.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict
import torch

from mixdog_phase1_single_tool.core import neural_co_jepa_g5 as _g5_core
from mixdog_phase1_single_tool.core.neural_co_jepa_g5 import (
    LEARNER_FIXED_SEED_G5,
    NeuralCOJEPAConfig,
    NeuralCOJEPAG5,
    StepBudgetTracker,
)
from mixdog_phase1_single_tool.eval.baselines_neural_g5 import (
    NeuralBaselineConfig,
    NeuralDirectMLP,
    NeuralIDMJEPA,
    NeuralSIGRegJEPA,
)


G5_PREREGISTERED_PLAN: Dict[str, Any] = {
    "path_id": "G-MIXDOG-05",
    "study_code": "P1ST-001",
    "approval_state": "PROPOSED_PENDING_USER_APPROVAL",
    "dev_seed_range": "1102001-1102024",
    "smoke_seed_non_reporting": 1102025,
    "fixed_learner_seed": LEARNER_FIXED_SEED_G5,
    "n_roots_dev": 24,
    "n_episodes_per_world": 180,
    "episode_horizon": 5,
    "torch_num_threads": 1,
    "arms": [
        "NEURAL_DEH_CO_JEPA",
        "NEURAL_DEH_NO_KURT",
        "NEURAL_SIGREG_JEPA",
        "NEURAL_IDM_JEPA",
        "NEURAL_DIRECT_MLP",
    ],
    "worlds_matrix": {
        "SOW1_sig001": {
            "world": "SOW-1",
            "obs_noise_std": 0.01,
            "arms": ["NEURAL_DEH_CO_JEPA", "NEURAL_DEH_NO_KURT", "NEURAL_SIGREG_JEPA", "NEURAL_IDM_JEPA", "NEURAL_DIRECT_MLP"],
        },
        "SOW1_sig008_H10": {
            "world": "SOW-1",
            "obs_noise_std": 0.08,
            "arms": ["NEURAL_DEH_CO_JEPA", "NEURAL_DEH_NO_KURT", "NEURAL_SIGREG_JEPA", "NEURAL_IDM_JEPA", "NEURAL_DIRECT_MLP"],
        },
        "SOW3_atanh_H8": {
            "world": "SOW-3",
            "obs_noise_std": 0.01,
            "arms": ["NEURAL_DEH_CO_JEPA", "NEURAL_DEH_NO_KURT", "NEURAL_SIGREG_JEPA", "NEURAL_IDM_JEPA", "NEURAL_DIRECT_MLP"],
        },
        "SOW4_negative_H9": {
            "world": "SOW-4",
            "obs_noise_std": 0.01,
            "arms": ["NEURAL_DEH_CO_JEPA", "NEURAL_SIGREG_JEPA", "NEURAL_IDM_JEPA"],
        },
    },
    # 18 arm-world runs/root * 24 roots = 432 runs; 2 starts * 350 steps = 700 steps/run -> 302,400 dev steps
    # + 18 * 700 = 12,600 smoke steps -> total 315,000 steps (cap 320,000 steps / 0.85 CPU-h at 1 torch thread)
    "steps_per_start": 350,
    "n_starts": 2,
    "steps_per_arm_world_root": 700,
    "planned_dev_steps": 302400,
    "planned_smoke_steps": 12600,
    "total_steps_cap": 320000,
    "estimated_cpu_hours_single_thread": 0.22,
    "cpu_hours_cap": 0.85,
    "protected_seeds_allowed": False,
    "official_confirmation_allowed": False,
}


def build_arm_models(obs_dim: int = 10, n_actions: int = 6) -> Dict[str, torch.nn.Module]:
    """Construct all 5 matched-budget Phase 1B arms bound directly to G5_PREREGISTERED_PLAN."""
    n_steps = int(G5_PREREGISTERED_PLAN["steps_per_start"])
    n_starts = int(G5_PREREGISTERED_PLAN["n_starts"])
    seed = int(G5_PREREGISTERED_PLAN["fixed_learner_seed"])

    cfg_deh = NeuralCOJEPAConfig(
        obs_dim=obs_dim, n_actions=n_actions, hidden_dim=32, n_steps=n_steps, n_starts=n_starts, learner_seed=seed
    )
    cfg_nokurt = NeuralCOJEPAConfig(
        obs_dim=obs_dim,
        n_actions=n_actions,
        hidden_dim=32,
        lam_kurt=0.0,
        cert_max_kurt=float("inf"),
        n_steps=n_steps,
        n_starts=n_starts,
        learner_seed=seed,
    )
    cfg_base = NeuralBaselineConfig(
        obs_dim=obs_dim, n_actions=n_actions, hidden_dim=32, n_steps=n_steps, n_starts=n_starts, learner_seed=seed
    )
    return {
        "NEURAL_DEH_CO_JEPA": NeuralCOJEPAG5(cfg_deh),
        "NEURAL_DEH_NO_KURT": NeuralCOJEPAG5(cfg_nokurt),
        "NEURAL_SIGREG_JEPA": NeuralSIGRegJEPA(cfg_base),
        "NEURAL_IDM_JEPA": NeuralIDMJEPA(cfg_base),
        "NEURAL_DIRECT_MLP": NeuralDirectMLP(cfg_base),
    }


def verify_plan_budget_integrity() -> StepBudgetTracker:
    """Verify exact arithmetic of G5_PREREGISTERED_PLAN via StepBudgetTracker without running steps."""
    runs_per_root = sum(len(spec["arms"]) for spec in G5_PREREGISTERED_PLAN["worlds_matrix"].values())
    per_run = int(G5_PREREGISTERED_PLAN["steps_per_start"]) * int(G5_PREREGISTERED_PLAN["n_starts"])
    if per_run != int(G5_PREREGISTERED_PLAN["steps_per_arm_world_root"]):
        raise RuntimeError("steps_per_arm_world_root mismatch")
    tracker = StepBudgetTracker(int(G5_PREREGISTERED_PLAN["total_steps_cap"]))
    dev_total = runs_per_root * int(G5_PREREGISTERED_PLAN["n_roots_dev"]) * per_run
    smoke_total = runs_per_root * per_run
    if dev_total != int(G5_PREREGISTERED_PLAN["planned_dev_steps"]):
        raise RuntimeError(f"planned_dev_steps mismatch: {dev_total}")
    if smoke_total != int(G5_PREREGISTERED_PLAN["planned_smoke_steps"]):
        raise RuntimeError(f"planned_smoke_steps mismatch: {smoke_total}")
    tracker.reserve(smoke_total)
    tracker.reserve(dev_total)
    return tracker


def _param_count(mod: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


def main() -> None:
    parser = argparse.ArgumentParser(description="G-MIXDOG-05 locked Phase 1B runner")
    parser.add_argument("--check-lock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(int(G5_PREREGISTERED_PLAN["torch_num_threads"]))

    if args.execute:
        if _g5_core.GRADIENT_LOCK_G_MIXDOG_05:
            raise PermissionError(
                "G-MIXDOG-05 execution is FORBIDDEN without explicit user approval. "
                "Executed gradient steps remain 0."
            )
        raise NotImplementedError(
            "Post-approval DEV execution entrypoint requires an explicit preregistration freeze commit after user approval."
        )

    tracker = verify_plan_budget_integrity()
    status: Dict[str, Any] = {
        "path_id": "G-MIXDOG-05",
        "lock_enforced": bool(_g5_core.GRADIENT_LOCK_G_MIXDOG_05),
        "executed_gradient_steps": int(_g5_core.EXECUTED_GRADIENT_STEPS_G_MIXDOG_05),
        "torch_num_threads": int(torch.get_num_threads()),
        "approval_state": G5_PREREGISTERED_PLAN["approval_state"],
        "budget_verified": {
            "planned_total_steps": tracker.allocated_steps,
            "total_steps_cap": tracker.total_steps_cap,
            "remaining_headroom": tracker.remaining,
            "estimated_cpu_hours_single_thread": G5_PREREGISTERED_PLAN["estimated_cpu_hours_single_thread"],
            "cpu_hours_cap": G5_PREREGISTERED_PLAN["cpu_hours_cap"],
        },
        "plan_summary": {
            "arms": G5_PREREGISTERED_PLAN["arms"],
            "dev_seed_range": G5_PREREGISTERED_PLAN["dev_seed_range"],
            "smoke_seed_non_reporting": G5_PREREGISTERED_PLAN["smoke_seed_non_reporting"],
            "n_episodes_per_world": G5_PREREGISTERED_PLAN["n_episodes_per_world"],
            "episode_horizon": G5_PREREGISTERED_PLAN["episode_horizon"],
        },
    }

    if args.check_lock and not _g5_core.GRADIENT_LOCK_G_MIXDOG_05:
        raise RuntimeError("Lock check FAILED: GRADIENT_LOCK_G_MIXDOG_05 is not True")

    if args.dry_run:
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(G5_PREREGISTERED_PLAN["smoke_seed_non_reporting"])
        obs_ep = torch.randn(108, 6, 10, generator=g)
        acts_ep = torch.randint(0, 6, (108, 5), generator=g)

        arms = build_arm_models(obs_dim=10, n_actions=6)
        dry_run_report: Dict[str, Any] = {}
        for name, mod in arms.items():
            before = [p.detach().clone() for p in mod.parameters()]
            res = mod.compute_loss_dry_run(obs_ep, acts_ep)
            # Explicit runtime checks (cannot be stripped by python -O)
            for pb, pa in zip(before, mod.parameters()):
                if pa.grad is not None:
                    raise RuntimeError(f"{name} unexpectedly populated .grad in dry-run")
                if not torch.equal(pb, pa):
                    raise RuntimeError(f"{name} unexpectedly mutated parameters in dry-run")
            dry_run_report[name] = {
                "param_count": _param_count(mod),
                "loss": float(res["loss"].item()),
                "all_finite": bool(all(torch.isfinite(v).all().item() for v in res.values())),
            }
        status["dry_run_forward_only_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        status["dry_run_arms"] = dry_run_report

    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()


