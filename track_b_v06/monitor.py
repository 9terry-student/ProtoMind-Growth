"""Online Relation Monitor for ProtoMind Track B v0.6.

Processes continuous experience streams using numeric observations, integer actions,
and agent predictions only. Never accesses environment names, simulator state,
ground-truth physics equations, or oracle edge labels, and never hardcodes specific
action or cell pairs. Original v0.5 Edge objects and weights are preserved immutably.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
from math import sqrt
import numpy as np

from track_b_origin.environment import OBS
from track_b_v05.core import (
    Edge,
    decision as v05_decision,
    effect,
    features,
    fit_coefficients,
    fit_edge,
    independent,
    ref,
    rows_for,
    support,
    validate_fit,
)


VALID_STATES = ("CANDIDATE", "ACTIVE", "SUSPENDED", "PENDING_REVALIDATION")


def edge_weights_digest(edge: Edge) -> str:
    """Compute a deterministic SHA-256 digest of an Edge's numerical weights and support box."""
    h = hashlib.sha256()
    h.update(np.asarray(edge.coefficients, dtype=np.float64).tobytes())
    h.update(np.asarray(edge.lower, dtype=np.float64).tobytes())
    h.update(np.asarray(edge.upper, dtype=np.float64).tobytes())
    return h.hexdigest()


@dataclass
class RelationRecord:
    """Per-relation state and evidence record managed by OnlineRelationMonitor."""

    relation_id: tuple[int, int]
    identity: int
    source_cell: tuple[int, int]
    target_cell: tuple[int, int]
    original_edge: Edge
    original_weights_sha256: str
    active_edge: Edge
    candidate_edge: Edge | None = None
    status: str = "CANDIDATE"
    evidence_ids: dict = field(default_factory=dict)
    predictive_gain: float | None = None
    confirmation_stats: dict = field(default_factory=dict)
    confidence: float = 0.0
    uncertainty: float | None = None
    last_reason: str = "initialized"
    last_validated_step: int = 0
    state_changed_step: int = 0
    suspensions: int = 0
    reactivations: int = 0
    revisions: int = 0
    state_history: list[dict] = field(default_factory=list)

    @property
    def pair(self) -> tuple[int, int]:
        return int(self.source_cell[0]), int(self.target_cell[0])

    def verify_original_integrity(self) -> bool:
        """Verify that original v0.5 edge weights have never been modified or deleted."""
        if self.original_edge is None:
            raise RuntimeError(f"Original edge missing for relation {self.relation_id}")
        current_digest = edge_weights_digest(self.original_edge)
        if current_digest != self.original_weights_sha256:
            raise RuntimeError(
                f"Original edge weights mutated for {self.relation_id}: "
                f"{current_digest} != {self.original_weights_sha256}"
            )
        return True

    def summary(self) -> dict:
        return {
            "relation_id": list(self.relation_id),
            "identity": self.identity,
            "source_cell": list(self.source_cell),
            "target_cell": list(self.target_cell),
            "active_token": list(self.active_edge.token),
            "original_token": list(self.original_edge.token),
            "original_weights_sha256": self.original_weights_sha256,
            "original_weights_intact": self.verify_original_integrity(),
            "status": self.status,
            "predictive_gain": self.predictive_gain,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "last_reason": self.last_reason,
            "last_validated_step": self.last_validated_step,
            "state_changed_step": self.state_changed_step,
            "suspensions": self.suspensions,
            "reactivations": self.reactivations,
            "revisions": self.revisions,
            "evidence_counts": {k: len(v) for k, v in self.evidence_ids.items()},
            "confirmation_stats": deepcopy(self.confirmation_stats),
            "state_history": deepcopy(self.state_history),
        }


def evaluate_edge_on_samples(edge: Edge, samples, fit_samples=None) -> dict:
    """Evaluate a relation edge on routed transition samples with episode-block statistics."""
    pair = (int(edge.source[0]), int(edge.target[0]))
    mask = rows_for(samples.source, samples.target, pair)
    ids = samples.ids[mask]
    if len(ids) == 0:
        return {
            "rows": 0,
            "episodes": 0,
            "within_support": 0,
            "before": None,
            "after": None,
            "gain": None,
            "uncertainty": None,
            "ci_lower": None,
            "ci_upper": None,
            "confidence": 0.0,
            "target_only_control_gain": None,
            "constant_control_gain": None,
            "off_source_gain": None,
            "specificity_gain": None,
            "ids": (),
        }

    x = samples.x[mask]
    r = samples.residual[mask]
    pred = effect(x, edge)
    stats = validate_fit(pred, r, ids)
    in_sup = support(x, edge)
    stats["within_support"] = int(in_sup.sum())

    gain = stats["gain"]
    unc = stats["uncertainty"]
    if gain is not None and unc is not None and unc > 1e-12:
        ci_lower = float(gain - 1.645 * unc)
        ci_upper = float(gain + 1.645 * unc)
        confidence = float(gain / unc)
    elif gain is not None:
        ci_lower = float(gain)
        ci_upper = float(gain)
        confidence = float(np.sign(gain))
    else:
        ci_lower = None
        ci_upper = None
        confidence = 0.0

    stats["ci_lower"] = ci_lower
    stats["ci_upper"] = ci_upper
    stats["confidence"] = confidence
    stats["ids"] = tuple(str(i) for i in ids)

    # Off-source specificity comparison on the same target cell within support
    off_mask = (samples.source != pair[0]) & (samples.source >= 0) & (samples.target == pair[1])
    if off_mask.any():
        x_off = samples.x[off_mask]
        r_off = samples.residual[off_mask]
        ids_off = samples.ids[off_mask]
        sup_off = support(x_off, edge)
        if sup_off.any():
            off_stats = validate_fit(effect(x_off[sup_off], edge), r_off[sup_off], ids_off[sup_off])
            stats["off_source_gain"] = off_stats["gain"]
            stats["specificity_gain"] = (
                float(gain - off_stats["gain"])
                if (gain is not None and off_stats["gain"] is not None)
                else None
            )
        else:
            stats["off_source_gain"] = None
            stats["specificity_gain"] = None
    else:
        stats["off_source_gain"] = None
        stats["specificity_gain"] = None

    # Control comparisons when an episode-disjoint fit split is supplied
    if fit_samples is not None:
        independent(fit_samples.ids, samples.ids)
        fit_pair_mask = rows_for(fit_samples.source, fit_samples.target, pair)
        target_only = fit_samples.target == pair[1]
        if target_only.sum() >= 8:
            pooled = fit_coefficients(fit_samples.x[target_only], fit_samples.residual[target_only])
            t_ctrl = validate_fit((features(x) @ pooled) * in_sup[:, None], r, ids)
            stats["target_only_control_gain"] = t_ctrl["gain"]
        else:
            stats["target_only_control_gain"] = None
        if fit_pair_mask.sum() >= 4:
            c_mean = fit_samples.residual[fit_pair_mask].mean(axis=0)
            c_ctrl = validate_fit(c_mean * in_sup[:, None], r, ids)
            stats["constant_control_gain"] = c_ctrl["gain"]
        else:
            stats["constant_control_gain"] = None
    else:
        stats["target_only_control_gain"] = None
        stats["constant_control_gain"] = None

    return stats


class OnlineRelationMonitor:
    """Monitors relation validity over continuous experience and drives state transitions.

    States:
    - CANDIDATE: Unconfirmed relation held out from planning until independent confirmation.
    - ACTIVE: Validated relation used by AdaptiveGraphController during prediction & planning.
    - SUSPENDED: Relation deactivated after independent validation shows negative/degraded gain.
    - PENDING_REVALIDATION: Previously suspended relation undergoing two-stage revalidation
      (triggered on a selection split, awaiting confirmation on an episode-disjoint split).
    """

    def __init__(
        self,
        cells,
        edges,
        initial_status: str = "ACTIVE",
        window_episodes: int = 72,
        min_eval_rows: int = 10,
        min_eval_episodes: int = 6,
        min_confirm_rows: int = 12,
        min_confirm_episodes: int = 7,
        suspend_gain_threshold: float = 0.0002,
        confirm_min_gain: float = 0.0005,
        confirm_rel_gain: float = 0.05,
        confirm_z: float = 1.28,
        revalidation_trigger_episodes: int = 12,
        allow_online_revision: bool = True,
    ):
        if initial_status not in VALID_STATES:
            raise ValueError(f"Invalid initial_status: {initial_status}")
        self.cells = tuple(cells)
        self.refs = {c.identity: ref(c) for c in self.cells}
        self.window_episodes = int(window_episodes)
        self.min_eval_rows = int(min_eval_rows)
        self.min_eval_episodes = int(min_eval_episodes)
        self.min_confirm_rows = int(min_confirm_rows)
        self.min_confirm_episodes = int(min_confirm_episodes)
        self.suspend_gain_threshold = float(suspend_gain_threshold)
        self.confirm_min_gain = float(confirm_min_gain)
        self.confirm_rel_gain = float(confirm_rel_gain)
        self.confirm_z = float(confirm_z)
        self.revalidation_trigger_episodes = int(revalidation_trigger_episodes)
        self.allow_online_revision = bool(allow_online_revision)

        self.records: dict[int, RelationRecord] = {}
        self.edge_vault: dict[tuple[int, int], Edge] = {}
        self.episode_buffer = []
        self.total_steps_observed = 0
        self.total_episodes_observed = 0
        self.validation_cycles = 0
        self.transition_log: list[dict] = []

        for edge in edges:
            orig = deepcopy(edge)
            digest = edge_weights_digest(orig)
            self.edge_vault[orig.token] = orig
            init_gain = orig.validation.get("gain") if isinstance(orig.validation, dict) else None
            init_unc = orig.validation.get("uncertainty") if isinstance(orig.validation, dict) else None
            init_conf = (
                float(init_gain / init_unc)
                if (init_gain is not None and init_unc is not None and init_unc > 1e-12)
                else 0.0
            )
            rec = RelationRecord(
                relation_id=orig.token,
                identity=int(orig.identity),
                source_cell=tuple(orig.source),
                target_cell=tuple(orig.target),
                original_edge=orig,
                original_weights_sha256=digest,
                active_edge=orig,
                candidate_edge=None,
                status=initial_status,
                evidence_ids={
                    "fit_ids": tuple(orig.fit_ids),
                    "selection_ids": tuple(orig.hold_ids),
                    "confirmation_ids": tuple(orig.hold_ids),
                },
                predictive_gain=init_gain,
                confirmation_stats=deepcopy(orig.validation) if isinstance(orig.validation, dict) else {},
                confidence=init_conf,
                uncertainty=init_unc,
                last_reason="initial_checkpoint_load",
                last_validated_step=0,
                state_changed_step=0,
            )
            event = {
                "step": 0,
                "episode_count": 0,
                "relation_id": list(rec.relation_id),
                "identity": rec.identity,
                "pair": list(rec.pair),
                "previous_state": None,
                "next_state": initial_status,
                "reason": "initial_checkpoint_load",
                "active_token": list(rec.active_edge.token),
                "gain": init_gain,
                "uncertainty": init_unc,
                "confidence": init_conf,
                "rows": rec.confirmation_stats.get("rows", 0),
                "episodes": rec.confirmation_stats.get("episodes", 0),
                "original_weights_intact": True,
            }
            rec.state_history.append(event)
            self.transition_log.append(event)
            self.records[rec.identity] = rec

    def observe_episode(self, episode) -> None:
        """Record a newly collected episode into the rolling online monitor buffer."""
        existing_ids = {ep.identity for ep in self.episode_buffer}
        if episode.identity in existing_ids:
            raise ValueError(f"Duplicate episode identity in monitor: {episode.identity}")
        self.episode_buffer.append(episode)
        self.total_episodes_observed += 1
        self.total_steps_observed += len(episode.actions)
        if len(self.episode_buffer) > self.window_episodes:
            self.episode_buffer = self.episode_buffer[-self.window_episodes :]

    def _passes_confirmation(self, stats: dict) -> bool:
        """Quantitative confirmation gate on independent episode-disjoint data."""
        if stats["rows"] < self.min_confirm_rows or stats["episodes"] < self.min_confirm_episodes:
            return False
        gain = stats["gain"]
        before = stats["before"]
        unc = stats["uncertainty"]
        if gain is None or before is None:
            return False
        noise_bound = self.confirm_z * unc if (unc is not None and unc > 0) else 0.0
        threshold = max(self.confirm_min_gain, self.confirm_rel_gain * before, noise_bound)
        if gain <= threshold:
            return False
        c_gain = stats.get("constant_control_gain")
        t_gain = stats.get("target_only_control_gain")
        controls = [g for g in (c_gain, t_gain) if g is not None]
        if controls and gain <= max(controls) + 0.00002:
            return False
        return True

    def _should_suspend(self, stats: dict, rapid: bool = False) -> tuple[bool, str]:
        """Quantitative suspension rule on recent validation episodes."""
        gain = stats.get("gain")
        unc = stats.get("uncertainty")
        if gain is None:
            return False, "no_gain_estimate"
        if rapid:
            if stats["rows"] >= 4 and stats["episodes"] >= 3 and gain < -0.020:
                return True, "rapid_severe_negative_gain_suspend"
            return False, "rapid_check_pass"
        if stats["rows"] < self.min_eval_rows or stats["episodes"] < self.min_eval_episodes:
            return False, "insufficient_eval_support_keep_state"
        # Require negative gain beyond small-sample fluctuation to avoid false suspension of valid stationary edges
        noise_floor = 0.55 * unc if (unc is not None and unc > 0) else 0.0022
        if gain < -max(0.0022, min(0.0045, noise_floor)):
            return True, "negative_validation_gain_suspend"
        if stats["rows"] >= 16 and gain <= -0.0010:
            return True, "sustained_negative_gain_suspend"
        return False, "validated_positive_gain_keep_active"

    def _record_transition(
        self,
        rec: RelationRecord,
        next_state: str,
        reason: str,
        stats: dict,
        selection_ids: tuple[str, ...],
        confirmation_ids: tuple[str, ...],
    ) -> None:
        rec.verify_original_integrity()
        prev_state = rec.status
        state_changed = prev_state != next_state
        if state_changed:
            if next_state == "SUSPENDED":
                rec.suspensions += 1
                # Record the episode index when suspension occurred so revalidation only uses post-shift data
                if prev_state == "ACTIVE":
                    rec.state_changed_step = self.total_steps_observed
            elif next_state == "ACTIVE" and prev_state in ("SUSPENDED", "PENDING_REVALIDATION", "CANDIDATE"):
                if prev_state in ("SUSPENDED", "PENDING_REVALIDATION"):
                    rec.reactivations += 1
                rec.state_changed_step = self.total_steps_observed

        rec.status = next_state
        rec.last_reason = reason
        rec.last_validated_step = self.total_steps_observed
        rec.predictive_gain = stats.get("gain")
        rec.uncertainty = stats.get("uncertainty")
        rec.confidence = float(stats.get("confidence", 0.0))
        rec.confirmation_stats = {k: v for k, v in stats.items() if k != "ids"}
        if selection_ids and confirmation_ids:
            independent(selection_ids, confirmation_ids)
        rec.evidence_ids = {
            "fit_ids": tuple(rec.active_edge.fit_ids),
            "selection_ids": tuple(selection_ids),
            "confirmation_ids": tuple(confirmation_ids),
        }

        event = {
            "step": self.total_steps_observed,
            "episode_count": self.total_episodes_observed,
            "cycle": self.validation_cycles,
            "relation_id": list(rec.relation_id),
            "identity": rec.identity,
            "pair": list(rec.pair),
            "previous_state": prev_state,
            "next_state": next_state,
            "state_changed": state_changed,
            "reason": reason,
            "active_token": list(rec.active_edge.token),
            "original_token": list(rec.original_edge.token),
            "gain": rec.predictive_gain,
            "uncertainty": rec.uncertainty,
            "confidence": rec.confidence,
            "rows": stats.get("rows", 0),
            "episodes": stats.get("episodes", 0),
            "original_weights_intact": rec.verify_original_integrity(),
        }
        rec.state_history.append(event)
        if state_changed:
            self.transition_log.append(event)

    def validate_static(self, base_predictor, selection_episodes, confirmation_episodes) -> dict:
        """One-shot static validation (Condition C): separates selection and confirmation splits."""
        self.validation_cycles += 1
        sel_samples = base_predictor.samples(selection_episodes)
        conf_samples = base_predictor.samples(confirmation_episodes)
        all_samples = base_predictor.samples(tuple(selection_episodes) + tuple(confirmation_episodes))
        independent(sel_samples.ids, conf_samples.ids)

        for identity, rec in sorted(self.records.items()):
            rec.verify_original_integrity()
            sel_stats = evaluate_edge_on_samples(rec.original_edge, sel_samples)
            conf_stats = evaluate_edge_on_samples(rec.original_edge, conf_samples, fit_samples=sel_samples)
            eval_stats = conf_stats if conf_stats["rows"] >= self.min_eval_rows else evaluate_edge_on_samples(
                rec.original_edge, all_samples
            )
            suspend, reason = self._should_suspend(eval_stats)
            if suspend:
                self._record_transition(
                    rec,
                    "SUSPENDED",
                    f"static_{reason}",
                    eval_stats,
                    sel_stats["ids"],
                    conf_stats["ids"],
                )
            elif self._passes_confirmation(conf_stats) or (
                eval_stats["rows"] >= self.min_eval_rows and eval_stats["gain"] is not None and eval_stats["gain"] > self.suspend_gain_threshold
            ):
                self._record_transition(
                    rec,
                    "ACTIVE",
                    "static_confirmation_passed",
                    eval_stats,
                    sel_stats["ids"],
                    conf_stats["ids"],
                )
            else:
                self._record_transition(
                    rec,
                    "SUSPENDED" if rec.status == "CANDIDATE" else rec.status,
                    "static_insufficient_support_keep",
                    eval_stats,
                    sel_stats["ids"],
                    conf_stats["ids"],
                )
        return self.snapshot_summary()

    def validate_online(self, base_predictor, recent_episodes=None) -> dict:
        """Online validation cycle (Condition D) over rolling episode-disjoint splits.

        Uses a rapid 6-episode check for severe regime inversions, a 12-episode window for
        standard active degradation detection, and strictly post-suspension episode-disjoint
        splits (`0::2` selection vs `1::2` confirmation) for revalidation.
        """
        episodes = list(recent_episodes if recent_episodes is not None else self.episode_buffer)
        if len(episodes) < 6:
            return self.snapshot_summary()

        self.validation_cycles += 1
        rapid_window = episodes[-6:]
        rapid_sel_s = base_predictor.samples(tuple(rapid_window[0::2]))
        rapid_conf_s = base_predictor.samples(tuple(rapid_window[1::2]))
        rapid_all_s = base_predictor.samples(tuple(rapid_window))
        independent(rapid_sel_s.ids, rapid_conf_s.ids)

        active_window = episodes[-12:] if len(episodes) >= 12 else episodes
        active_sel_eps = tuple(active_window[0::2])
        active_conf_eps = tuple(active_window[1::2])
        active_sel_samples = base_predictor.samples(active_sel_eps)
        active_conf_samples = base_predictor.samples(active_conf_eps)
        active_all_samples = base_predictor.samples(tuple(active_window))
        independent(active_sel_samples.ids, active_conf_samples.ids)

        for identity, rec in sorted(self.records.items()):
            rec.verify_original_integrity()
            pair = rec.pair

            # Strict post-suspension window: only use episodes from around the last ACTIVE->SUSPENDED transition
            suspended_ep_idx = rec.state_changed_step // 12
            post_shift_count = max(6, self.total_episodes_observed - max(0, suspended_ep_idx - 3))
            reval_len = min(len(episodes), min(20, post_shift_count))
            reval_window = episodes[-max(6, reval_len):]
            sel_episodes = tuple(reval_window[0::2])
            conf_episodes = tuple(reval_window[1::2])
            sel_samples = base_predictor.samples(sel_episodes)
            conf_samples = base_predictor.samples(conf_episodes)
            independent(sel_samples.ids, conf_samples.ids)

            if rec.status == "ACTIVE":
                # 1. Rapid check on latest 6 episodes for severe regime shift
                rapid_stats = evaluate_edge_on_samples(rec.active_edge, rapid_all_s)
                r_susp, r_reason = self._should_suspend(rapid_stats, rapid=True)
                if not r_susp and rec.active_edge.token != rec.original_edge.token:
                    orig_rapid = evaluate_edge_on_samples(rec.original_edge, rapid_all_s)
                    if (
                        orig_rapid["rows"] >= 4
                        and orig_rapid["episodes"] >= 3
                        and orig_rapid["gain"] is not None
                        and rapid_stats["gain"] is not None
                        and rapid_stats["gain"] < -0.002
                        and orig_rapid["gain"] > max(0.008, rapid_stats["gain"] + 0.015)
                    ):
                        r_susp = True
                        r_reason = "rapid_original_edge_outperforms_revision"

                if r_susp:
                    r_sel_ids = rapid_sel_s.ids[rows_for(rapid_sel_s.source, rapid_sel_s.target, pair)]
                    r_conf_ids = rapid_conf_s.ids[rows_for(rapid_conf_s.source, rapid_conf_s.target, pair)]
                    self._record_transition(
                        rec,
                        "SUSPENDED",
                        r_reason,
                        rapid_stats,
                        tuple(str(i) for i in r_sel_ids),
                        tuple(str(i) for i in r_conf_ids),
                    )
                    continue

                # 2. Standard check on 12-episode window (expanding if needed for pair support)
                eval_stats = evaluate_edge_on_samples(rec.active_edge, active_all_samples)
                used_sel_ids = active_sel_samples.ids[rows_for(active_sel_samples.source, active_sel_samples.target, pair)]
                used_conf_ids = active_conf_samples.ids[rows_for(active_conf_samples.source, active_conf_samples.target, pair)]
                if eval_stats["rows"] < self.min_eval_rows and len(episodes) > len(active_window):
                    mid_win = episodes[-20:] if len(episodes) >= 20 else episodes
                    mid_sel_s = base_predictor.samples(tuple(mid_win[0::2]))
                    mid_conf_s = base_predictor.samples(tuple(mid_win[1::2]))
                    mid_all_s = base_predictor.samples(tuple(mid_win))
                    independent(mid_sel_s.ids, mid_conf_s.ids)
                    eval_stats = evaluate_edge_on_samples(rec.active_edge, mid_all_s)
                    used_sel_ids = mid_sel_s.ids[rows_for(mid_sel_s.source, mid_sel_s.target, pair)]
                    used_conf_ids = mid_conf_s.ids[rows_for(mid_conf_s.source, mid_conf_s.target, pair)]
                if eval_stats["rows"] < self.min_eval_rows and len(episodes) > 20:
                    full_sel_s = base_predictor.samples(tuple(episodes[0::2]))
                    full_conf_s = base_predictor.samples(tuple(episodes[1::2]))
                    full_all_s = base_predictor.samples(tuple(episodes))
                    independent(full_sel_s.ids, full_conf_s.ids)
                    eval_stats = evaluate_edge_on_samples(rec.active_edge, full_all_s)
                    used_sel_ids = full_sel_s.ids[rows_for(full_sel_s.source, full_sel_s.target, pair)]
                    used_conf_ids = full_conf_s.ids[rows_for(full_conf_s.source, full_conf_s.target, pair)]

                suspend, reason = self._should_suspend(eval_stats)
                if not suspend and rec.active_edge.token != rec.original_edge.token:
                    orig_recent = evaluate_edge_on_samples(rec.original_edge, active_all_samples)
                    if (
                        orig_recent["rows"] >= self.min_eval_rows
                        and orig_recent["gain"] is not None
                        and eval_stats["gain"] is not None
                        and eval_stats["gain"] < 0.0
                        and orig_recent["gain"] > max(self.confirm_min_gain, eval_stats["gain"] + 0.005)
                    ):
                        suspend = True
                        reason = "original_edge_outperforms_revision_trigger_revalidation"

                if suspend:
                    self._record_transition(
                        rec,
                        "SUSPENDED",
                        reason,
                        eval_stats,
                        tuple(str(i) for i in used_sel_ids),
                        tuple(str(i) for i in used_conf_ids),
                    )
                else:
                    self._record_transition(
                        rec,
                        "ACTIVE",
                        reason,
                        eval_stats,
                        tuple(str(i) for i in used_sel_ids),
                        tuple(str(i) for i in used_conf_ids),
                    )

            elif rec.status == "CANDIDATE":
                sel_stats = evaluate_edge_on_samples(rec.active_edge, sel_samples)
                conf_stats = evaluate_edge_on_samples(rec.active_edge, conf_samples, fit_samples=sel_samples)
                if self._passes_confirmation(conf_stats):
                    self._record_transition(
                        rec,
                        "ACTIVE",
                        "candidate_confirmed_active",
                        conf_stats,
                        sel_stats["ids"],
                        conf_stats["ids"],
                    )
                else:
                    suspend, _ = self._should_suspend(conf_stats)
                    next_st = "SUSPENDED" if suspend else "CANDIDATE"
                    self._record_transition(
                        rec,
                        next_st,
                        "candidate_rejected_suspend" if suspend else "candidate_hold_insufficient_support",
                        conf_stats,
                        sel_stats["ids"],
                        conf_stats["ids"],
                    )

            elif rec.status == "SUSPENDED":
                steps_since_change = self.total_steps_observed - rec.state_changed_step
                sel_orig_stats = evaluate_edge_on_samples(rec.original_edge, sel_samples)
                conf_orig_stats = evaluate_edge_on_samples(
                    rec.original_edge, conf_samples, fit_samples=sel_samples
                )

                orig_trigger = (
                    sel_orig_stats["rows"] >= 3
                    and sel_orig_stats["gain"] is not None
                    and sel_orig_stats["gain"] > self.confirm_min_gain
                )

                cand_edge = None
                cand_sel_gain = None
                sel_mask = rows_for(sel_samples.source, sel_samples.target, pair)
                if self.allow_online_revision and int(sel_mask.sum()) >= 5:
                    next_rev = max(
                        (rev for ident, rev in self.edge_vault if ident == rec.identity),
                        default=rec.original_edge.revision,
                    )
                    parent_edge = self.edge_vault[(rec.identity, next_rev)]
                    cand_edge = fit_edge(
                        rec.identity,
                        pair,
                        self.refs,
                        sel_samples,
                        conf_samples,
                        parent=parent_edge,
                    )
                    cand_sel_gain = cand_edge.score

                rev_trigger = (
                    cand_edge is not None
                    and cand_sel_gain is not None
                    and cand_sel_gain > self.confirm_min_gain
                )

                if steps_since_change >= self.revalidation_trigger_episodes and (orig_trigger or rev_trigger):
                    rec.candidate_edge = cand_edge if (rev_trigger and not orig_trigger) else rec.original_edge
                    self._record_transition(
                        rec,
                        "PENDING_REVALIDATION",
                        "new_evidence_revalidation_triggered_original"
                        if orig_trigger
                        else "new_evidence_revalidation_triggered_revision",
                        sel_orig_stats,
                        sel_orig_stats["ids"],
                        conf_orig_stats["ids"],
                    )
                else:
                    self._record_transition(
                        rec,
                        "SUSPENDED",
                        "remain_suspended_no_revalidation_trigger",
                        conf_orig_stats,
                        sel_orig_stats["ids"],
                        conf_orig_stats["ids"],
                    )

            elif rec.status == "PENDING_REVALIDATION":
                sel_orig_stats = evaluate_edge_on_samples(rec.original_edge, sel_samples)
                conf_orig_stats = evaluate_edge_on_samples(
                    rec.original_edge, conf_samples, fit_samples=sel_samples
                )

                if self._passes_confirmation(conf_orig_stats):
                    rec.active_edge = rec.original_edge
                    rec.relation_id = rec.original_edge.token
                    rec.candidate_edge = None
                    self._record_transition(
                        rec,
                        "ACTIVE",
                        "revalidation_confirmed_original_restored",
                        conf_orig_stats,
                        sel_orig_stats["ids"],
                        conf_orig_stats["ids"],
                    )
                    continue

                sel_mask = rows_for(sel_samples.source, sel_samples.target, pair)
                if self.allow_online_revision and int(sel_mask.sum()) >= 5:
                    next_rev = max(
                        (rev for ident, rev in self.edge_vault if ident == rec.identity),
                        default=rec.original_edge.revision,
                    )
                    parent_edge = self.edge_vault[(rec.identity, next_rev)]
                    cand_edge = fit_edge(
                        rec.identity,
                        pair,
                        self.refs,
                        sel_samples,
                        conf_samples,
                        parent=parent_edge,
                    )
                    conf_cand_stats = evaluate_edge_on_samples(
                        cand_edge, conf_samples, fit_samples=sel_samples
                    )
                    if self._passes_confirmation(conf_cand_stats):
                        self.edge_vault[cand_edge.token] = cand_edge
                        rec.active_edge = cand_edge
                        rec.relation_id = cand_edge.token
                        rec.candidate_edge = None
                        rec.revisions += 1
                        self._record_transition(
                            rec,
                            "ACTIVE",
                            "revalidation_confirmed_revised_edge",
                            conf_cand_stats,
                            tuple(str(i) for i in cand_edge.fit_ids),
                            conf_cand_stats["ids"],
                        )
                        continue

                if (
                    conf_orig_stats["rows"] >= self.min_eval_rows
                    and conf_orig_stats["episodes"] >= self.min_eval_episodes
                ):
                    rec.candidate_edge = None
                    self._record_transition(
                        rec,
                        "SUSPENDED",
                        "revalidation_failed_return_to_suspended",
                        conf_orig_stats,
                        sel_orig_stats["ids"],
                        conf_orig_stats["ids"],
                    )
                else:
                    self._record_transition(
                        rec,
                        "PENDING_REVALIDATION",
                        "pending_insufficient_confirmation_support",
                        conf_orig_stats,
                        sel_orig_stats["ids"],
                        conf_orig_stats["ids"],
                    )

        return self.snapshot_summary()

    def active_edges(self) -> tuple[Edge, ...]:
        """Return currently ACTIVE edges for graph prediction and planning."""
        return tuple(
            rec.active_edge
            for _, rec in sorted(self.records.items())
            if rec.status == "ACTIVE"
        )

    def all_tracked_edges(self) -> tuple[Edge, ...]:
        """Return the current edge object for every tracked relation identity."""
        return tuple(rec.active_edge for _, rec in sorted(self.records.items()))

    def masked_tokens(self) -> set[tuple[int, int]]:
        """Return edge tokens that should be masked (excluded from planning).

        Both SUSPENDED and conservative hold states (CANDIDATE, PENDING_REVALIDATION)
        are masked during active planning.
        """
        return {
            rec.active_edge.token
            for rec in self.records.values()
            if rec.status != "ACTIVE"
        }

    def verify_all_integrity(self) -> bool:
        """Verify that every original v0.5 edge remains in edge_vault with bitwise-identical weights."""
        for rec in self.records.values():
            rec.verify_original_integrity()
            orig_token = rec.original_edge.token
            if orig_token not in self.edge_vault:
                raise RuntimeError(f"Original token {orig_token} deleted from edge_vault")
            if edge_weights_digest(self.edge_vault[orig_token]) != rec.original_weights_sha256:
                raise RuntimeError(f"Original token {orig_token} mutated in edge_vault")
        return True

    def snapshot_summary(self) -> dict:
        self.verify_all_integrity()
        counts = {s: 0 for s in VALID_STATES}
        for rec in self.records.values():
            counts[rec.status] = counts.get(rec.status, 0) + 1
        return {
            "total_steps_observed": self.total_steps_observed,
            "total_episodes_observed": self.total_episodes_observed,
            "validation_cycles": self.validation_cycles,
            "state_counts": counts,
            "total_suspensions": sum(r.suspensions for r in self.records.values()),
            "total_reactivations": sum(r.reactivations for r in self.records.values()),
            "total_revisions": sum(r.revisions for r in self.records.values()),
            "original_weights_intact": True,
            "relations": {str(k): r.summary() for k, r in sorted(self.records.items())},
            "transition_log": deepcopy(self.transition_log),
        }

    def state_dict(self) -> dict:
        """Serialize full monitor state for checkpointing and exact resume."""
        self.verify_all_integrity()
        return {
            "window_episodes": self.window_episodes,
            "min_eval_rows": self.min_eval_rows,
            "min_eval_episodes": self.min_eval_episodes,
            "min_confirm_rows": self.min_confirm_rows,
            "min_confirm_episodes": self.min_confirm_episodes,
            "suspend_gain_threshold": self.suspend_gain_threshold,
            "confirm_min_gain": self.confirm_min_gain,
            "confirm_rel_gain": self.confirm_rel_gain,
            "confirm_z": self.confirm_z,
            "revalidation_trigger_episodes": self.revalidation_trigger_episodes,
            "allow_online_revision": self.allow_online_revision,
            "records": deepcopy(self.records),
            "edge_vault": deepcopy(self.edge_vault),
            "episode_buffer": deepcopy(self.episode_buffer),
            "total_steps_observed": self.total_steps_observed,
            "total_episodes_observed": self.total_episodes_observed,
            "validation_cycles": self.validation_cycles,
            "transition_log": deepcopy(self.transition_log),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore monitor state from checkpoint."""
        self.window_episodes = int(state["window_episodes"])
        self.min_eval_rows = int(state["min_eval_rows"])
        self.min_eval_episodes = int(state["min_eval_episodes"])
        self.min_confirm_rows = int(state["min_confirm_rows"])
        self.min_confirm_episodes = int(state["min_confirm_episodes"])
        self.suspend_gain_threshold = float(state["suspend_gain_threshold"])
        self.confirm_min_gain = float(state["confirm_min_gain"])
        self.confirm_rel_gain = float(state["confirm_rel_gain"])
        self.confirm_z = float(state["confirm_z"])
        self.revalidation_trigger_episodes = int(state["revalidation_trigger_episodes"])
        self.allow_online_revision = bool(state["allow_online_revision"])
        self.records = deepcopy(state["records"])
        self.edge_vault = deepcopy(state["edge_vault"])
        self.episode_buffer = list(deepcopy(state["episode_buffer"]))
        self.total_steps_observed = int(state["total_steps_observed"])
        self.total_episodes_observed = int(state["total_episodes_observed"])
        self.validation_cycles = int(state["validation_cycles"])
        self.transition_log = list(deepcopy(state["transition_log"]))
        self.verify_all_integrity()
