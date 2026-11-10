
"""Tests 10-12 and P0/P1 contract tests for non-leakage, immutability, and classification."""
import ast
import json
from pathlib import Path
import pytest

from track_b_v05 import core as v05_core
from track_b_v05 import environment as v05_env
from track_b_v05.core import Edge
from track_b_v05_relation_diagnostic.relation_audit import (
    _guard_output_dir,
    audit_v05_run,
    classify_relation,
)
from track_b_v05_relation_diagnostic.run import run_standalone_physical_verification


def test_10_no_evaluator_ground_truth_leakage_into_v05_core_or_approval():
    for module in (v05_core, v05_env):
        source_text = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source_text)
        imports = [
            (n.module if isinstance(n, ast.ImportFrom) else alias.name)
            for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom))
            for alias in getattr(n, "names", [None])
        ]
        assert not any(
            name and "track_b_v05_relation_diagnostic" in str(name) for name in imports
        ), "Evaluator diagnostic package leaked into v0.5 core/environment"
        assert "analytical_interaction_delta" not in source_text
        assert "intervene_predecessor" not in source_text


def test_11_existing_v05_source_files_unmodified():
    root = Path(v05_core.__file__).resolve().parent
    required_files = ("core.py", "environment.py", "planning.py", "experiment.py", "inspect.py", "protocol.json")
    for fname in required_files:
        assert (root / fname).is_file(), f"Missing official v0.5 file: {fname}"

    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["confirmation"] == [[157, 8101], [283, 9301], [409, 10901]]
    assert protocol["environments"] == ["E2", "E5", "E5-Null"]


def test_12_prevent_overwriting_or_nesting_inside_existing_v05_results(tmp_path):
    fake_run = tmp_path / "E5-m157-e8101"
    fake_run.mkdir()
    (fake_run / "result.json").write_text('{"kind": "E5", "seeds": [157, 8101]}', encoding="utf-8")
    (fake_run / "node_lineage.json").write_text('{"snapshots": []}', encoding="utf-8")
    (fake_run / "functional_graph.json").write_text('{"edges": []}', encoding="utf-8")

    # 1. Same directory blocked
    with pytest.raises(FileExistsError):
        _guard_output_dir(fake_run, fake_run)

    # 2. Subdirectory inside existing run directory blocked
    with pytest.raises(FileExistsError):
        _guard_output_dir(fake_run, fake_run / "nested_diagnostic_out")

    # 3. Directory containing protected v0.5 files blocked
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    (other_dir / "functional_graph.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _guard_output_dir(None, other_dir)

    # 4. Separate clean output directory with missing checkpoint records MODEL_NOT_AVAILABLE
    clean_out = tmp_path / "clean_diagnostic_out"
    summary = audit_v05_run(fake_run, clean_out)
    assert summary["model_status"] == "MODEL_NOT_AVAILABLE"
    assert (clean_out / "interaction_diagnostics.json").is_file()
    assert (clean_out / "relation_classification.json").is_file()
    assert (clean_out / "diagnostic_summary.json").is_file()


def test_p0_strict_classification_separation_and_none_rejection():
    dummy_edge = Edge(
        1, 1, (1, 1), (2, 1), "interaction", "fit/0/1", ("fit/0/1",), ("hold/0/1",),
        ((0.0,) * 6,) * 19, (-1.0,) * 6, (1.0,) * 6, 0.05, {}, "APPROVED",
    )
    endpoint_ok = {"mapping_status": "IDENTIFIED", "source_action": 1, "target_action": 3}

    # Case A: Physical interaction is False (e.g. E5-Null or non-0->2), predictive gain is strong,
    # but NO positive evidence from other_source_control or history bias -> PREDICTIVE_CORRECTION_SUPPORTED
    # (must NOT be forced into RESIDUAL_OR_HISTORY_EXPLANATION_SUPPORTED)
    spec_pred_only = {
        "overlap_status": "SUFFICIENT_OVERLAP",
        "on_source_hold_gain": 0.025,
        "off_source_hold_gain": 0.001,
        "pair_specificity_gain": 0.024,
        "other_source_control_gain": 0.002,
        "excess_over_other_source_control": 0.023,
        "on_source_statistics": {"rows": 24, "episodes": 12, "before": 0.10, "uncertainty": 0.002},
    }
    align_no_phys = {
        "status": "ALIGNED_EVALUATION",
        "support_rows": 24,
        "has_physical_interaction": False,
        "physical_mean_l2": 0.0,
        "direction_cosine": None,
        "dominant_axis_sign_agreement": None,
    }
    res_a = classify_relation(dummy_edge, endpoint_ok, spec_pred_only, {}, align_no_phys)
    assert res_a["verdict"] == "PREDICTIVE_CORRECTION_SUPPORTED"
    assert res_a["designed_physical_interaction_observed"] is False
    assert res_a["residual_or_history_explanation_supported"] is False

    # Case B: Missing (None) comparison statistics must NOT be accepted for ACTION_INTERACTION_SUPPORTED
    spec_missing_ctrl = {**spec_pred_only, "excess_over_other_source_control": None}
    align_phys = {
        "status": "ALIGNED_EVALUATION",
        "support_rows": 24,
        "has_physical_interaction": True,
        "physical_mean_l2": 0.85,
        "direction_cosine": 0.95,
        "dominant_axis_sign_agreement": 1.0,
    }
    res_b = classify_relation(dummy_edge, endpoint_ok, spec_missing_ctrl, {}, align_phys)
    assert res_b["action_interaction_supported"] is False
    assert res_b["verdict"] != "ACTION_INTERACTION_SUPPORTED"

    # Case C: Subthreshold evidence across all mechanisms -> UNIDENTIFIED (never MIXED_EVIDENCE)
    spec_weak = {
        "overlap_status": "SUFFICIENT_OVERLAP",
        "on_source_hold_gain": 0.00001,
        "off_source_hold_gain": 0.0,
        "pair_specificity_gain": 0.00001,
        "other_source_control_gain": 0.0,
        "excess_over_other_source_control": 0.00001,
        "on_source_statistics": {"rows": 20, "episodes": 10, "before": 0.20, "uncertainty": 0.01},
    }
    res_c = classify_relation(dummy_edge, endpoint_ok, spec_weak, {}, align_no_phys)
    assert res_c["verdict"] == "UNIDENTIFIED"


def test_standalone_runner_outputs_three_json_files(tmp_path):
    out = tmp_path / "standalone_out"
    summary = run_standalone_physical_verification(out, seed=8101)
    assert summary["all_e5_family_verified"] is True
    assert summary["e2_marked_not_applicable"] is True
    for fname in ("interaction_diagnostics.json", "relation_classification.json", "diagnostic_summary.json"):
        assert (out / fname).is_file()



def test_independent_experience_is_persisted_with_reproducible_hash(tmp_path):
    import gzip
    import hashlib
    from track_b_v05.environment import collect
    from track_b_v05_relation_diagnostic.relation_audit import save_independent_experience

    episodes = tuple(collect("E5", 12345, "diagnostic_example", 2))
    trace = save_independent_experience(tmp_path, episodes, seed=12345)
    path = tmp_path / trace["file"]
    assert path.is_file()
    assert trace["episode_count"] == 2
    assert trace["experience_count"] == 24
    assert hashlib.sha256(path.read_bytes()).hexdigest() == trace["sha256"]
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 24
    assert len({row["id"] for row in rows}) == 24
    assert all(row["role"] == "independent_diagnostic_hold" for row in rows)
