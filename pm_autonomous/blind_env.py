"""Oracle-firewalled blind compositional environment session, disjoint seed manager, and post-hoc evaluator.

Strictly enforces P05 (no oracle truth to learner/planner/detector) and P13 (experimental honesty):
- ``BlindEnvSession`` exposes ONLY ``reset() -> np.ndarray`` and ``step(action: int) -> np.ndarray``.
  The underlying ``BlindWorldSpec``, phase labels, transition boundaries, true axes, true thresholds,
  and true slopes are encapsulated in private closure state and NEVER exposed on any public attribute.
- ``evaluate_blind_learner`` runs ONLY after learner updates are complete (post-hoc under ``torch.no_grad``).
- ``generate_disjoint_dev_seeds`` draws fresh >= 10^12 seeds via ``secrets.randbits(63)`` that are strictly
  disjoint from frozen v0.10.1 confirmation seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import secrets
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .core import atomic_write_json, load_json, utc_now_iso

FROZEN_V101_CONFIRMATION_SEEDS: frozenset[int] = frozenset(
    {
        63083277394004022,
        7917379207594146228,
        824433268663013618,
        2911887205455775606,
        5054589877160319998,
    }
)

DEFAULT_SCHEDULE: Tuple[Tuple[str, int], ...] = (
    ("old", 16),
    ("A", 32),
    ("B", 32),
    ("C", 32),
    ("ABC", 16),
    ("old", 16),
)


def _ensure_baseline_on_path(baseline_root: Path) -> None:
    bstr = str(Path(baseline_root).resolve())
    if bstr not in sys.path:
        sys.path.insert(0, bstr)


def generate_disjoint_dev_seeds(
    count: int,
    *,
    registry_path: Optional[Path] = None,
    purpose: str = "continuous_autonomous_dev",
    existing_exclude: Iterable[int] = (),
    baseline_root: Optional[Path] = None,
    min_eligible_plans: int = 0,
    resume_registered_batch: bool = False,
) -> List[int]:
    """Generate fresh cryptographically random seeds (>= 10^12) disjoint from frozen confirmation seeds."""
    excluded = set(FROZEN_V101_CONFIRMATION_SEEDS) | {int(s) for s in existing_exclude}
    if registry_path and Path(registry_path).exists():
        reg = load_json(registry_path)
        if resume_registered_batch:
            batches = reg.get("batches", [])
            prior = [batch for batch in batches if batch.get("purpose") == purpose]
            if prior:
                seeds = prior[0]["seeds"]
                other_seeds = {s for batch in batches if batch.get("purpose") != purpose for s in batch["seeds"]}
                if (
                    len(prior) != 1 or len(seeds) != count or len(set(seeds)) != count
                    or any(type(s) is not int or not 10**12 <= s < 2**63 or s in excluded | other_seeds
                           for s in seeds)
                    or prior[0].get("min_eligible_plans") != min_eligible_plans
                ):
                    raise RuntimeError("INTEGRITY_FAILURE:registered development seed batch differs")
                return seeds
        elif any(batch.get("purpose") == purpose for batch in reg.get("batches", [])):
            raise RuntimeError("INTEGRITY_FAILURE:development seed purpose was already issued")
        for batch in reg.get("batches", []):
            excluded.update(int(s) for s in batch.get("seeds", []))

    suite_fn = None
    if int(min_eligible_plans) > 0:
        if baseline_root is None:
            raise ValueError("baseline_root is required when min_eligible_plans > 0")
        _ensure_baseline_on_path(baseline_root)
        from track_b_v101.experiment import suite as _suite_fn

        suite_fn = _suite_fn

    seeds: List[int] = []
    attempts = 0
    max_attempts = max(200, int(count) * 50)
    while len(seeds) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Failed to sample {count} disjoint seeds satisfying min_eligible_plans={min_eligible_plans}")
        cand = secrets.randbits(63)
        if cand >= 10**12 and cand not in excluded:
            excluded.add(cand)
            if suite_fn is not None:
                tasks = suite_fn(cand)
                elig_count = sum(
                    1 for t in tasks
                    if (t.get("eligible") if isinstance(t, dict) else getattr(t, "eligible", False))
                )
                if elig_count < int(min_eligible_plans):
                    continue
            seeds.append(cand)

    if registry_path:
        rp = Path(registry_path)
        reg = load_json(rp) if rp.exists() else {"schema": "pm_dev_seed_registry_v1", "batches": []}
        reg["batches"].append(
            {
                "created_at": utc_now_iso(),
                "purpose": purpose,
                "seeds": seeds,
                "disjoint_from_v101_confirmation": True,
                "min_eligible_plans": int(min_eligible_plans),
            }
        )
        atomic_write_json(rp, reg)
    return seeds


def assert_seeds_disjoint_from_frozen(seeds: Sequence[int]) -> None:
    bad = [int(s) for s in seeds if int(s) in FROZEN_V101_CONFIRMATION_SEEDS]
    if bad:
        raise RuntimeError(f"FORBIDDEN_OPERATION:confirmation_seed_reuse_detected:{bad}")


@dataclass(frozen=True)
class ObservationEpisode:
    """Oracle-free observation episode consumed by learners."""

    index: int
    x0: np.ndarray
    actions: np.ndarray
    outcomes: np.ndarray


class BlindEnvSession:
    """Strict oracle-free trajectory generator wrapping frozen ``BlindWorld``.

    Learners can call ``reset()`` and ``step(action)`` or ``run_episode(policy_fn)``
    without any access to phase names, boundaries, ``BlindWorldSpec``, or oracle slopes.
    """

    def __init__(
        self,
        seed: int,
        baseline_root: Path,
        *,
        schedule: Sequence[Tuple[str, int]] = DEFAULT_SCHEDULE,
        episode_length: int = 16,
        episode_seed_offset: int = 0,
    ) -> None:
        if int(seed) in FROZEN_V101_CONFIRMATION_SEEDS:
            raise RuntimeError("FORBIDDEN_OPERATION:BlindEnvSession_refuses_frozen_confirmation_seed")
        _ensure_baseline_on_path(baseline_root)
        from track_b_origin.representation import advance, initial
        from track_b_v101.worlds import BlindWorld, BlindWorldSpec

        self._seed = int(seed)
        self._episode_seed_offset = int(episode_seed_offset)
        self._schedule = tuple((str(k), int(n)) for k, n in schedule)
        self._flat_kinds = [kind for kind, count in self._schedule for _ in range(count)]
        self._episode_length = int(episode_length)
        self._spec = BlindWorldSpec(self._seed)
        self._initial_fn = initial
        self._advance_fn = advance
        self._world_cls = BlindWorld
        self._ep_cursor = 0
        self._active_env = None
        self._step_in_ep = 0

    @property
    def total_episodes(self) -> int:
        return len(self._flat_kinds)

    @property
    def episode_length(self) -> int:
        return self._episode_length

    @property
    def episodes_completed(self) -> int:
        return self._ep_cursor

    def reset_episode(self) -> np.ndarray:
        if self._ep_cursor >= len(self._flat_kinds):
            raise StopIteration("All scheduled episodes exhausted")
        kind = self._flat_kinds[self._ep_cursor]
        ep_seed = self._seed + self._episode_seed_offset + 1000 + self._ep_cursor * 53
        self._active_env = self._world_cls(kind, ep_seed, spec=self._spec)
        raw_obs = self._active_env.reset()
        self._step_in_ep = 0
        return np.asarray(raw_obs[:6], dtype=np.float32).copy()

    def step(self, action: int) -> np.ndarray:
        if self._active_env is None:
            raise RuntimeError("Call reset_episode() before step()")
        if not (0 <= int(action) < 5):
            raise ValueError(f"Invalid action {action}; expected 0..4")
        nxt = self._active_env.step(int(action))
        self._step_in_ep += 1
        if self._step_in_ep >= self._episode_length:
            self._ep_cursor += 1
            self._active_env = None
        return np.asarray(nxt[:6], dtype=np.float32).copy()

    def collect_episode(
        self,
        action_selector: Optional[Callable[[np.ndarray, int, int], int]] = None,
    ) -> ObservationEpisode:
        """Collect one episode using either a learner-supplied active policy or uniform random actions."""
        ep_idx = self._ep_cursor
        x0 = self.reset_episode()
        history = self._initial_fn(x0.copy())
        fallback_rng = np.random.default_rng(self._seed + self._episode_seed_offset + 97 + ep_idx * 31)
        actions = np.zeros(self._episode_length, dtype=np.int64)
        outcomes = np.zeros((self._episode_length, 6), dtype=np.float32)
        for t in range(self._episode_length):
            if action_selector is not None:
                act = int(action_selector(history.copy(), ep_idx, t))
            else:
                act = int(fallback_rng.integers(5))
            obs_next = self.step(act)
            actions[t] = act
            outcomes[t] = obs_next
            history = self._advance_fn(history, act, obs_next)
        return ObservationEpisode(
            index=ep_idx,
            x0=x0.copy(),
            actions=actions,
            outcomes=outcomes,
        )


def _rollout_planner_action(
    predict_seq_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    history: np.ndarray,
    horizon: int,
    axis: int,
    goal: float,
    source: int,
    sequences_arr: np.ndarray,
) -> int:
    pred_end = predict_seq_fn(history, sequences_arr, source)
    best_idx = int(np.argmin(np.abs(pred_end[:, axis] - goal)))
    return int(sequences_arr[best_idx, 0])


def evaluate_blind_learner(
    *,
    seed: int,
    baseline_root: Path,
    predict_batch_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    rollout_seq_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    discovered_specs: Dict[int, Dict[str, Any]],
    discovered_slots: Iterable[int],
    gate_events: Sequence[Dict[str, Any]] = (),
    causal_ablation_hooks: Optional[Dict[str, Callable[[], None]]] = None,
) -> Dict[str, Any]:
    """Post-hoc evaluator on frozen learner predictions, relation discovery, and unseen planning tasks.

    NEVER called inside learner training or action selection.
    """
    assert_seeds_disjoint_from_frozen([seed])
    _ensure_baseline_on_path(baseline_root)
    from track_b_origin.representation import advance, initial
    from track_b_v101.experiment import is_match, suite
    from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind, sequences

    spec = BlindWorldSpec(int(seed))
    truth_by_slot = {int(r["slot"]): r for r in spec.relations.values()}
    truth_by_name = {name: int(r["slot"]) for name, r in spec.relations.items()}

    # 1. Per-phase dynamics prediction accuracy
    pred_rows = []
    for j, kind in enumerate(("old", "A", "B", "C", "ABC")):
        ep = collect_blind(kind, int(seed) + 600000 + j * 119, f"eval/{kind}", spec, length=48)
        x_arr, a_arr = ep.histories(), ep.actions
        _, targets = predict_batch_fn(x_arr, a_arr, np.full(len(a_arr), -1, dtype=np.int64))
        src = np.roll(targets, 1)
        src[0] = -1
        p_arr, _ = predict_batch_fn(x_arr, a_arr, src)
        err = np.abs(p_arr - ep.outcomes)
        pred_rows.append(
            {
                "kind": kind,
                "mse": round(float(np.mean(err * err)), 6),
                "mae": round(float(np.mean(err)), 6),
                "within_012": round(float(np.mean(err <= 0.12)), 6),
            }
        )

    # 2. Relation discovery precision / recall
    found_slots = {int(s) for s in discovered_slots}
    matched_slots = sorted(
        s for s in found_slots if s in truth_by_slot and is_match(discovered_specs.get(s), truth_by_slot[s])
    )
    matched_names = sorted(
        name for name, slot in truth_by_name.items() if slot in matched_slots
    )
    non_old_truth = {int(r["slot"]) for name, r in spec.relations.items() if name != "old"}
    non_old_matched = sorted(s for s in matched_slots if s in non_old_truth)
    old_matched = int(truth_by_name["old"] in matched_slots)

    approved = [e for e in gate_events if e.get("approved")]
    false_slot_approvals = [e for e in approved if int(e.get("slot", -1)) not in truth_by_slot]
    wrong_spec_approvals = [
        e
        for e in approved
        if int(e.get("slot", -1)) not in truth_by_slot
        or not is_match(e.get("spec"), truth_by_slot[int(e["slot"])])
    ]
    null_candidates = [e for e in gate_events if int(e.get("slot", -1)) not in truth_by_slot]

    # 3. Unseen compositional planning suite
    tasks = suite(int(seed))
    seq_cache = {h: sequences(h) for h in range(1, 6)}

    def _run_tasks(step_predict_fn: Callable, step_rollout_fn: Callable) -> List[Dict[str, Any]]:
        rows = []
        for task in tasks:
            env = BlindWorld("ABC", task["reset_seed"], spec, disable=task["disabled"])
            env.reset()
            env.obs = np.array(task["start"][:6], copy=True)
            history = np.array(task["start"], copy=True)
            source = -1
            actual = env.obs
            for _rem in range(task["horizon"], 0, -1):
                seq_arr = seq_cache.get(_rem)
                if seq_arr is None:
                    seq_arr = sequences(_rem)
                    seq_cache[_rem] = seq_arr
                act = _rollout_planner_action(
                    step_rollout_fn, history, _rem, task["axis"], task["goal"], source, seq_arr
                )
                _, tgt = step_predict_fn(history[None], np.array([act], dtype=np.int64), np.array([source], dtype=np.int64))
                actual = env.step(act)
                history = advance(history, act, actual)
                source = int(tgt[0])
            err = float(abs(float(actual[task["axis"]]) - float(task["goal"])))
            rows.append(
                {
                    "tag": task["tag"],
                    "instance": int(task["instance"]),
                    "eligible": bool(task["eligible"]),
                    "success": bool(err <= task["tolerance"]),
                    "error": round(err, 6),
                    "oracle_best": round(float(task["oracle_best"]), 6),
                    "regret": round(max(0.0, err - float(task["oracle_best"])), 6),
                }
            )
        return rows

    plan_rows = _run_tasks(predict_batch_fn, rollout_seq_fn)
    eligible_rows = [r for r in plan_rows if r["eligible"]]
    unreach_rows = [r for r in plan_rows if r["tag"] == "unreachable"]

    causal_interventions: Dict[str, Any] = {}
    if causal_ablation_hooks:
        for mode_name, hook_fn in causal_ablation_hooks.items():
            hook_fn()
            abl_rows = _run_tasks(predict_batch_fn, rollout_seq_fn)
            abl_elig = [r for r in abl_rows if r["eligible"]]
            causal_interventions[mode_name] = {
                "eligible_successes": sum(int(r["success"]) for r in abl_elig),
                "eligible_total": len(abl_elig),
                "mean_eligible_error": round(sum(r["error"] for r in abl_elig) / max(1, len(abl_elig)), 6),
            }

    return {
        "seed": int(seed),
        "prediction": pred_rows,
        "mean_eval_mse": round(sum(r["mse"] for r in pred_rows) / len(pred_rows), 6),
        "discovery": {
            "total_true_relations": len(truth_by_slot),
            "found_slots": sorted(found_slots),
            "matched_slots": matched_slots,
            "matched_names": matched_names,
            "slot_precision": round(len(found_slots & set(truth_by_slot)) / len(found_slots), 4) if found_slots else 0.0,
            "slot_recall": round(len(found_slots & set(truth_by_slot)) / len(truth_by_slot), 4),
            "precision": round(len(matched_slots) / len(found_slots), 4) if found_slots else 0.0,
            "recall": round(len(matched_slots) / len(truth_by_slot), 4),
            "old_matched": old_matched,
            "non_old_matched_count": len(non_old_matched),
            "non_old_total": len(non_old_truth),
            "non_old_recall": round(len(non_old_matched) / max(1, len(non_old_truth)), 4),
            "approvals": len(approved),
            "wrong_approvals": len(wrong_spec_approvals),
            "false_slot_approvals": len(false_slot_approvals),
            "false_slot_approval_rate": round(len(false_slot_approvals) / len(approved), 4) if approved else 0.0,
            "null_candidate_fp_rate": round(len(false_slot_approvals) / len(null_candidates), 4) if null_candidates else 0.0,
        },
        "planning": {
            "eligible_plans": len(eligible_rows),
            "eligible_successes": sum(int(r["success"]) for r in eligible_rows),
            "eligible_success_rate": round(sum(int(r["success"]) for r in eligible_rows) / max(1, len(eligible_rows)), 4),
            "mean_eligible_error": round(sum(r["error"] for r in eligible_rows) / max(1, len(eligible_rows)), 6),
            "mean_eligible_oracle_gap": round(sum(r["regret"] for r in eligible_rows) / max(1, len(eligible_rows)), 6),
            "unreachable_false_positives": sum(int(r["success"]) for r in unreach_rows),
            "tasks": plan_rows,
        },
        "causal_interventions": causal_interventions,
    }
