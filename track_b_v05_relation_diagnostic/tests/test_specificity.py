
"""Tests 7-9 and P0 regressions for Specificity, Support Overlap, and Cell-Action Mapping."""
import numpy as np

from track_b_origin.concepts import Cell
from track_b_origin.environment import OBS
from track_b_v05.core import fit_edge
from track_b_v05_relation_diagnostic.relation_audit import (
    Samples,
    classify_relation,
    evaluate_physical_alignment,
)
from track_b_v05_relation_diagnostic.specificity import (
    evaluate_edge_specificity,
    resolve_cell_action_map,
)


def _make_synthetic_samples(prefix: str, seed: int, n_episodes: int, mode: str) -> Samples:
    rng = np.random.default_rng(seed)
    xs, acts, ys, ids, srcs, tgts, resids = [], [], [], [], [], [], []
    for ep in range(n_episodes):
        prev_cell = -1
        for step in range(12):
            x = rng.uniform(-0.6, 0.6, size=(28,)).astype(np.float32)
            x[0] = abs(x[0]) + 0.15
            # Cell 10 corresponds to action 0; Cell 20 corresponds to action 2; Cell 30 to action 1
            choice = step % 3
            if choice == 0:
                cell_id, act = 10, 0
            elif choice == 1:
                cell_id, act = 20, 2
            else:
                cell_id, act = 30, 1
            # Add extra transitions (30 -> 20) so target=20 has both on-source (10->20) and off-source (30->20)
            if ep % 2 == 1 and step % 2 == 0:
                cell_id, act = 30, 1
            elif ep % 2 == 1 and step % 2 == 1:
                cell_id, act = 20, 2

            r = rng.normal(0.0, 0.02, size=(OBS,)).astype(np.float32)
            if mode == "true_interaction" and prev_cell == 10 and cell_id == 20:
                r[2] += 1.70 * x[0]
            elif mode == "target_residual" and cell_id == 20:
                r[1] += 0.85 * x[0]

            y = x[:OBS] + r
            xs.append(x)
            acts.append(act)
            ys.append(y)
            ids.append(f"{prefix}/{ep}/{step}")
            srcs.append(prev_cell)
            tgts.append(cell_id)
            resids.append(r)
            prev_cell = cell_id
    return Samples(
        np.stack(xs),
        np.array(acts, dtype=int),
        np.stack(ys),
        np.array(ids),
        np.array(srcs, dtype=int),
        np.array(tgts, dtype=int),
        np.stack(resids),
    )


def test_7_on_source_off_source_independence_and_specificity_separation():
    refs = {10: (10, 1), 20: (20, 1), 30: (30, 1)}
    fit_int = _make_synthetic_samples("fit_i", 101, 24, "true_interaction")
    hold_int = _make_synthetic_samples("hold_i", 202, 24, "true_interaction")
    edge_int = fit_edge(1, (10, 20), refs, fit_int, hold_int)
    spec_int = evaluate_edge_specificity(edge_int, fit_int, hold_int)

    assert set(spec_int["sample_ids"]["on_source_hold_ids"]).isdisjoint(
        spec_int["sample_ids"]["off_source_support_hold_ids"]
    )
    assert spec_int["overlap_status"] == "SUFFICIENT_OVERLAP"
    assert spec_int["on_source_hold_gain"] > 0.10
    assert spec_int["off_source_hold_gain"] < 0.0
    assert spec_int["pair_specificity_gain"] > 0.15

    fit_res = _make_synthetic_samples("fit_r", 303, 24, "target_residual")
    hold_res = _make_synthetic_samples("hold_r", 404, 24, "target_residual")
    edge_res = fit_edge(2, (10, 20), refs, fit_res, hold_res)
    spec_res = evaluate_edge_specificity(edge_res, fit_res, hold_res)
    assert spec_res["other_source_control_gain"] > 0.8 * spec_res["on_source_hold_gain"]


def test_8_insufficient_common_support_overlap_and_zero_support_alignment_guard():
    refs = {10: (10, 1), 20: (20, 1), 30: (30, 1)}
    fit_s = _make_synthetic_samples("fit_s", 11, 24, "true_interaction")
    hold_s = _make_synthetic_samples("hold_s", 22, 24, "true_interaction")
    # Shift all off-source (30 -> 20) states far outside the support box of (10 -> 20)
    off_mask = (hold_s.source == 30) & (hold_s.target == 20)
    shifted_x = hold_s.x.copy()
    shifted_x[off_mask, :OBS] += 10.0
    hold_disjoint = Samples(
        shifted_x, hold_s.a, hold_s.y, hold_s.ids, hold_s.source, hold_s.target, hold_s.residual
    )
    edge = fit_edge(1, (10, 20), refs, fit_s, hold_disjoint)
    spec = evaluate_edge_specificity(edge, fit_s, hold_disjoint)
    assert spec["overlap_status"] == "INSUFFICIENT_OVERLAP"
    assert spec["pair_specificity_gain"] is None

    # P0 check: if all on-source evaluation rows lie outside edge support, alignment returns INSUFFICIENT_SUPPORT
    on_mask = (hold_s.source == 10) & (hold_s.target == 20)
    out_of_box_x = hold_s.x.copy()
    out_of_box_x[on_mask, :OBS] += 25.0
    hold_oob = Samples(
        out_of_box_x, hold_s.a, hold_s.y, hold_s.ids, hold_s.source, hold_s.target, hold_s.residual
    )
    fake_probe = {
        "status": "MEASURED",
        "has_physical_interaction": True,
        "physical_deltas": np.ones(( int(on_mask.sum()), OBS ), dtype=np.float32),
        "dominant_axis": 2,
    }
    align = evaluate_physical_alignment(edge, hold_oob, fake_probe)
    assert align["status"] == "INSUFFICIENT_SUPPORT"
    assert align["support_rows"] == 0
    assert align["direction_cosine"] is None
    cls = classify_relation(
        edge,
        {"mapping_status": "IDENTIFIED", "source_action": 0, "target_action": 2},
        spec_int := evaluate_edge_specificity(edge, fit_s, hold_s),
        {},
        align,
    )
    assert cls["verdict"] != "ACTION_INTERACTION_SUPPORTED"


def test_9_edge_cell_id_and_action_id_confusion_prevented_and_unrouted_rejected():
    # Cell IDs 10, 20, 30 map to actions 0, 2, 1 (deliberately non-matching IDs)
    cells = (
        Cell(10, 1, 0, np.zeros(12), 2.0, np.zeros((13, 6)), ("fit/0",)),
        Cell(20, 1, 2, np.zeros(12), 2.0, np.zeros((13, 6)), ("fit/1",)),
        Cell(30, 1, 1, np.zeros(12), 2.0, np.zeros((13, 6)), ("fit/2",)),
    )
    samples = _make_synthetic_samples("map", 55, 8, "true_interaction")
    resolved = resolve_cell_action_map(cells, samples=samples)
    assert resolved[(10, 1)]["status"] == "IDENTIFIED" and resolved[(10, 1)]["action"] == 0
    assert resolved[(20, 1)]["status"] == "IDENTIFIED" and resolved[(20, 1)]["action"] == 2
    assert resolved[(10, 1)]["cell_id_equals_action_id"] is False

    # Without routed samples, must NOT claim IDENTIFIED
    unverified = resolve_cell_action_map(cells, samples=None)
    assert unverified[(10, 1)]["status"] == "UNIDENTIFIED"
    assert unverified[(10, 1)]["action"] is None

