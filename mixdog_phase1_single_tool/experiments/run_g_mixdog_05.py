"""Phase 1B Neural DEH-CO-JEPA (G-MIXDOG-05) Runner — Hard-Locked & Ledger-Gated Executor.

Modes:
- `--check-lock` / `--dry-run`: zero backward passes, zero optimizer steps.
- `--execute --mode smoke|dev --confirm-authorized-ledger`:
  Refuses execution unless `records/G_MIXDOG_05_AUTHORITY_LEDGER.json` is in state
  `AUTHORIZED_ACTIVE` with a verified 40-char `freeze_commit_sha`, `pre_execution_audit_verdict=PASS`,
  and (for `--mode dev`) a verified passed smoke run on seed 1102025.
  Sets `torch.set_num_threads(1)`, holds an exclusive OS lockfile, authorizes every step BEFORE
  `optimizer.step()`, saves per-run `.pt` checkpoints + both starts' histories, runs matched
  non-gradient reference baselines (ACOR-V3 and Stage-2-removed B2; 0 grad steps), verifies
  checkpoint round-trip & ledger consistency, and ALWAYS restores `GRADIENT_LOCK_G_MIXDOG_05=True`
  (plus permanent `COMPLETED_LOCKED_DO_NOT_REEXECUTE` on DEV completion).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Dict, List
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
from mixdog_phase1_single_tool.eval.g05_eval_and_adjudicator import (
    adjudicate_g05_dev,
    build_g05_world_bundle,
    check_smoke_pass_criteria,
    evaluate_direct_mlp_arm,
    evaluate_neural_latent_arm,
    evaluate_nongrad_reference,
    reload_and_reevaluate_checkpoint,
    sanitize_json_strict,
    save_checkpoint_bundle,
)
from mixdog_phase1_single_tool.experiments.g05_authority_ledger import (
    AuthorityLedgerLock,
    DEFAULT_LEDGER_PATH,
    G05AuthorityLedger,
    verify_ledger_against_results,
)


PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
RESULTS_DIR = PKG_ROOT / "results"


G5_PREREGISTERED_PLAN: Dict[str, Any] = {
    "path_id": "G-MIXDOG-05",
    "study_code": "P1ST-001",
    "approval_state": "CONDITIONAL_APPROVAL_LOCKED_UNTIL_FREEZE_AND_AUDIT_PASS",
    "dev_seed_range": "1102001-1102024",
    "dev_seeds": list(range(1102001, 1102025)),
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
            "arms": [
                "NEURAL_DEH_CO_JEPA",
                "NEURAL_DEH_NO_KURT",
                "NEURAL_SIGREG_JEPA",
                "NEURAL_IDM_JEPA",
                "NEURAL_DIRECT_MLP",
            ],
        },
        "SOW1_sig008_H10": {
            "world": "SOW-1",
            "obs_noise_std": 0.08,
            "arms": [
                "NEURAL_DEH_CO_JEPA",
                "NEURAL_DEH_NO_KURT",
                "NEURAL_SIGREG_JEPA",
                "NEURAL_IDM_JEPA",
                "NEURAL_DIRECT_MLP",
            ],
        },
        "SOW3_atanh_H8": {
            "world": "SOW-3",
            "obs_noise_std": 0.01,
            "arms": [
                "NEURAL_DEH_CO_JEPA",
                "NEURAL_DEH_NO_KURT",
                "NEURAL_SIGREG_JEPA",
                "NEURAL_IDM_JEPA",
                "NEURAL_DIRECT_MLP",
            ],
        },
        "SOW4_negative_H9": {
            "world": "SOW-4",
            "obs_noise_std": 0.01,
            "arms": [
                "NEURAL_DEH_CO_JEPA",
                "NEURAL_SIGREG_JEPA",
                "NEURAL_IDM_JEPA",
            ],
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
    "headroom_steps": 5000,
    "full_root_rerun_steps": 12600,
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


def _write_json_atomic(path: Path, payload: Dict[str, Any], refuse_overwrite: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_overwrite and path.exists():
        raise FileExistsError(f"Refusing to overwrite protected result file: {path}")
    text = json.dumps(sanitize_json_strict(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if refuse_overwrite:
            os.link(tmp_name, str(path))
            os.unlink(tmp_name)
        else:
            os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_frozen_code_matches_commit(expected_sha: str) -> None:
    """Verify HEAD matches freeze_commit_sha and frozen code directories have zero uncommitted edits."""
    if not (REPO_ROOT / ".git").exists():
        return
    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().lower()
    if head != expected_sha.strip().lower():
        raise PermissionError(
            f"Frozen code mismatch: git HEAD={head} != ledger freeze_commit_sha={expected_sha}"
        )
    dirty = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "status",
            "--porcelain",
            "mixdog_phase1_single_tool/core",
            "mixdog_phase1_single_tool/eval",
            "mixdog_phase1_single_tool/experiments",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        raise PermissionError(
            f"Refusing to execute with uncommitted code changes under core/eval/experiments:\n{dirty}"
        )


def _execute_g05_mode(
    mode: str,
    ledger_path: Path,
    out_path: Path,
    ckpt_dir: Path,
) -> Dict[str, Any]:
    """Executes authorized smoke (1 root) or DEV (24 roots) strictly gated by persistent authority ledger."""
    verify_plan_budget_integrity()
    if mode == "dev":
        if "smoke" in out_path.name.lower():
            raise ValueError("DEV output path must not contain 'smoke'")
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing DEV result file: {out_path}")
    elif mode == "smoke":
        low = out_path.name.lower()
        if "smoke" not in low or "g05" not in low:
            raise ValueError("Smoke output path must contain both 'g05' and 'smoke' to protect Phase 1A artifacts")
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing G-05 smoke result file: {out_path}")
    else:
        raise ValueError(f"Invalid mode: {mode}")

    ledger = G05AuthorityLedger(ledger_path)
    roots_list = (
        [int(G5_PREREGISTERED_PLAN["smoke_seed_non_reporting"])]
        if mode == "smoke"
        else list(G5_PREREGISTERED_PLAN["dev_seeds"])
    )
    per_run_steps = int(G5_PREREGISTERED_PLAN["steps_per_arm_world_root"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with AuthorityLedgerLock(ledger_path):
        data = ledger.load()
        ledger.reconcile_stale_in_flight_locked(data)
        ledger.assert_authorized_for_mode(data, mode)
        _verify_frozen_code_matches_commit(str(data["freeze_commit_sha"]))

        wall_t0 = time.perf_counter()
        cpu_t0 = time.process_time()
        root_records: List[Dict[str, Any]] = []
        saved_ckpt_paths: List[Path] = []

        # Activate core gradient lock strictly within this exclusive ledger scope, ALWAYS restored in finally
        _g5_core.GRADIENT_LOCK_G_MIXDOG_05 = False
        try:
            for r_idx, root_seed in enumerate(roots_list):
                root_worlds: Dict[str, Any] = {}
                for wkey, wspec in G5_PREREGISTERED_PLAN["worlds_matrix"].items():
                    bundle_cpu_t0 = time.process_time()
                    bundle = build_g05_world_bundle(
                        root_seed=root_seed,
                        world_key=wkey,
                        n_episodes_train=int(G5_PREREGISTERED_PLAN["n_episodes_per_world"]),
                        horizon_train=int(G5_PREREGISTERED_PLAN["episode_horizon"]),
                    )
                    ledger.record_nongrad_ref_cpu(data, (time.process_time() - bundle_cpu_t0) / 3600.0)
                    arm_models = build_arm_models(obs_dim=bundle.spec.obs_dim, n_actions=bundle.spec.n_actions)
                    neural_arms_out: Dict[str, Any] = {}

                    for arm_name in wspec["arms"]:
                        mod = arm_models[arm_name]
                        run_key = f"{mode}:root_{root_seed}:{wkey}:{arm_name}"
                        pre_step_guard, state_box = ledger.begin_run(
                            data,
                            run_key=run_key,
                            mode=mode,
                            root_seed=root_seed,
                            world_key=wkey,
                            arm=arm_name,
                            requested_steps=per_run_steps,
                            is_lock_active_fn=lambda: bool(_g5_core.GRADIENT_LOCK_G_MIXDOG_05),
                        )
                        try:
                            fit_res = mod.fit_episodes(
                                bundle.train_ds.batch,
                                max_steps_budget=per_run_steps,
                                pre_step_guard=pre_step_guard,
                            )
                            fit_diag_dict = asdict(fit_res) if hasattr(fit_res, "__dataclass_fields__") else dict(fit_res)
                            model_steps = int(fit_diag_dict.get("executed_steps", -1))
                            if model_steps != int(state_box["consumed_steps"]):
                                raise RuntimeError(
                                    f"Step counter divergence on {run_key}: "
                                    f"model_reported={model_steps} vs pre_step_guard={state_box['consumed_steps']}"
                                )
                            if arm_name == "NEURAL_DIRECT_MLP":
                                eval_metrics = evaluate_direct_mlp_arm(mod, bundle)  # type: ignore[arg-type]
                            else:
                                eval_metrics = evaluate_neural_latent_arm(arm_name, mod, bundle)

                            ckpt_path = ckpt_dir / f"root_{root_seed}_{wkey}_{arm_name}.pt"
                            ckpt_sha = save_checkpoint_bundle(
                                ckpt_path,
                                arm_name=arm_name,
                                model=mod,
                                fit_diagnostics=fit_diag_dict,
                                start_histories=list(getattr(mod, "start_histories_", [])),
                                recon_meta=bundle.recon_meta,
                                eval_metrics=eval_metrics,
                                executed_steps=int(state_box["consumed_steps"]),
                            )
                            try:
                                rel_ckpt = ckpt_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                            except ValueError:
                                rel_ckpt = ckpt_path.resolve().as_posix()
                            delta_cpu_h = ledger.finish_run(
                                data,
                                run_key=run_key,
                                state_box=state_box,
                                succeeded=True,
                                status_label=str(fit_diag_dict.get("status", "UNKNOWN")),
                                checkpoint_path=rel_ckpt,
                                checkpoint_sha256=ckpt_sha,
                            )
                            saved_ckpt_paths.append(ckpt_path)
                            neural_arms_out[arm_name] = {
                                "executed_steps": int(state_box["consumed_steps"]),
                                "model_reported_steps": model_steps,
                                "cpu_hours": round(delta_cpu_h, 8),
                                "fit_diagnostics": fit_diag_dict,
                                "start_histories": list(getattr(mod, "start_histories_", [])),
                                "eval_metrics": eval_metrics,
                                "checkpoint_path": rel_ckpt,
                                "checkpoint_sha256": ckpt_sha,
                            }
                        except Exception as exc:
                            ledger.finish_run(
                                data,
                                run_key=run_key,
                                state_box=state_box,
                                succeeded=False,
                                status_label="FAILED",
                                checkpoint_path=None,
                                checkpoint_sha256=None,
                                error=repr(exc),
                            )
                            raise

                    # Matched non-gradient Phase 1A references (0 gradient steps; CPU counted inside hard cap!)
                    ng_cpu_t0 = time.process_time()
                    nongrad_refs = {
                        "NONGRAD_ACOR_V3": evaluate_nongrad_reference(True, bundle),
                        "NONGRAD_ACOR_V3_NO_STAGE2": evaluate_nongrad_reference(False, bundle),
                    }
                    ledger.record_nongrad_ref_cpu(data, (time.process_time() - ng_cpu_t0) / 3600.0)

                    root_worlds[wkey] = {
                        "recon_meta": bundle.recon_meta,
                        "neural_arms": neural_arms_out,
                        "nongrad_refs": nongrad_refs,
                    }

                root_records.append({"root_index": r_idx, "root_seed": int(root_seed), "worlds": root_worlds})
                # Write atomic incremental progress file for DEV visibility without touching final out_path
                if mode == "dev":
                    prog_path = RESULTS_DIR / "p1st001_g05_dev_progress_partial.json"
                    _write_json_atomic(
                        prog_path,
                        {
                            "mode": "dev_partial",
                            "completed_roots": r_idx + 1,
                            "total_roots": len(roots_list),
                            "last_root_seed": int(root_seed),
                            "cumulative_charged_steps": G05AuthorityLedger.total_charged_steps(data),
                            "cumulative_cpu_hours": round(G05AuthorityLedger.total_cpu_hours(data), 6),
                            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                        refuse_overwrite=False,
                    )
        finally:
            _g5_core.GRADIENT_LOCK_G_MIXDOG_05 = True

        wall_s = time.perf_counter() - wall_t0
        cpu_h_total = (time.process_time() - cpu_t0) / 3600.0

        # Independent zero-step checkpoint round-trip verification (all 18 in smoke; representative sample in dev)
        rt_cpu_t0 = time.process_time()
        roundtrip_checks = []
        check_targets = saved_ckpt_paths if mode == "smoke" else saved_ckpt_paths[:18]
        for cp in check_targets:
            chk = reload_and_reevaluate_checkpoint(cp)
            roundtrip_checks.append(
                {
                    "checkpoint": cp.name,
                    "matched": chk["matched"],
                    "max_abs_diff": chk["max_abs_diff"],
                    "mismatched_keys": chk["mismatched_keys"],
                }
            )
        ckpt_roundtrip_ok = all(c["matched"] for c in roundtrip_checks)
        ledger.record_nongrad_ref_cpu(data, (time.process_time() - rt_cpu_t0) / 3600.0, enforce_cap=False)

        payload: Dict[str, Any] = {
            "schema_version": "p1st001_g05_results_v1",
            "study_code": "P1ST-001",
            "path_id": "G-MIXDOG-05",
            "mode": mode,
            "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "freeze_commit_sha": data.get("freeze_commit_sha"),
            "torch_num_threads": int(torch.get_num_threads()),
            "wall_seconds": round(wall_s, 3),
            "measured_cpu_hours_total": round(cpu_h_total, 6),
            "ledger_cumulative_charged_steps": G05AuthorityLedger.total_charged_steps(data),
            "ledger_cumulative_cpu_hours": round(G05AuthorityLedger.total_cpu_hours(data), 6),
            "plan": G5_PREREGISTERED_PLAN,
            "checkpoint_roundtrip_verification": {
                "n_checked": len(roundtrip_checks),
                "all_matched": ckpt_roundtrip_ok,
                "details": roundtrip_checks,
            },
            "roots": root_records,
        }

        ledger_check = verify_ledger_against_results(data, payload, mode=mode, repo_root=REPO_ROOT)
        payload["ledger_consistency_check"] = ledger_check

        if mode == "smoke":
            smoke_verdict = check_smoke_pass_criteria(payload, ledger_check, ckpt_roundtrip_ok)
            payload["smoke_pass_verdict"] = smoke_verdict
            out_sha = _write_json_atomic(out_path, payload, refuse_overwrite=True)
            ledger.record_smoke_gate_result(
                data,
                passed=bool(smoke_verdict["passed"]),
                result_path=out_path,
                criteria_summary=smoke_verdict,
            )
            return {
                "mode": "smoke",
                "output_path": str(out_path),
                "output_sha256": out_sha,
                "smoke_pass_verdict": smoke_verdict,
                "ledger_consistency_check": ledger_check,
            }

        # DEV adjudication + atomic non-overwriting publish + permanent ledger re-lock
        adjudication = adjudicate_g05_dev(payload)
        payload["adjudication"] = adjudication
        out_sha = _write_json_atomic(out_path, payload, refuse_overwrite=True)
        ledger.finalize_and_relock(
            data,
            dev_result_path=out_path,
            summary_note=(
                f"DEV 24-root execution completed: {adjudication['supported_count']}/"
                f"{adjudication['total_hypotheses']} hypotheses SUPPORTED; "
                f"ledger_consistent={ledger_check['consistent']}"
            ),
        )
        return {
            "mode": "dev",
            "output_path": str(out_path),
            "output_sha256": out_sha,
            "supported_count": adjudication["supported_count"],
            "total_hypotheses": adjudication["total_hypotheses"],
            "verdicts": {k: v["verdict"] for k, v in adjudication["verdicts"].items()},
            "ledger_consistency_check": ledger_check,
            "final_ledger_state": data["state"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="G-MIXDOG-05 locked & ledger-gated Phase 1B runner")
    parser.add_argument("--check-lock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mode", choices=["smoke", "dev"], default="smoke")
    parser.add_argument("--confirm-authorized-ledger", action="store_true")
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(int(G5_PREREGISTERED_PLAN["torch_num_threads"]))

    if args.execute:
        if not args.confirm_authorized_ledger:
            raise PermissionError(
                "G-MIXDOG-05 execution requires explicit --confirm-authorized-ledger AND an AUTHORIZED_ACTIVE ledger."
            )
        ledger = G05AuthorityLedger(args.ledger_path)
        data = ledger.load()
        ledger.assert_authorized_for_mode(data, args.mode)
        out_path = args.output or (
            RESULTS_DIR / ("p1st001_g05_smoke_nonreporting.json" if args.mode == "smoke" else "p1st001_g05_dev_results.json")
        )
        ckpt_dir = args.ckpt_dir or (
            RESULTS_DIR / ("g05_checkpoints_smoke" if args.mode == "smoke" else "g05_checkpoints_dev")
        )
        summary = _execute_g05_mode(args.mode, args.ledger_path, out_path, ckpt_dir)
        print(json.dumps(sanitize_json_strict(summary), indent=2, ensure_ascii=False, allow_nan=False))
        return

    tracker = verify_plan_budget_integrity()
    ledger_state = None
    if args.ledger_path.exists():
        ldata = G05AuthorityLedger(args.ledger_path).load()
        ledger_state = {
            "state": ldata["state"],
            "total_charged_steps": G05AuthorityLedger.total_charged_steps(ldata),
            "total_cpu_hours": round(G05AuthorityLedger.total_cpu_hours(ldata), 6),
            "smoke_passed": bool(ldata["smoke_gate"].get("smoke_passed", False)),
        }

    status: Dict[str, Any] = {
        "path_id": "G-MIXDOG-05",
        "lock_enforced": bool(_g5_core.GRADIENT_LOCK_G_MIXDOG_05),
        "executed_gradient_steps": int(_g5_core.EXECUTED_GRADIENT_STEPS_G_MIXDOG_05),
        "torch_num_threads": int(torch.get_num_threads()),
        "approval_state": G5_PREREGISTERED_PLAN["approval_state"],
        "authority_ledger": ledger_state,
        "budget_verified": {
            "planned_total_steps": tracker.allocated_steps,
            "total_steps_cap": tracker.total_steps_cap,
            "remaining_headroom": tracker.remaining,
            "full_root_rerun_steps": G5_PREREGISTERED_PLAN["full_root_rerun_steps"],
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



