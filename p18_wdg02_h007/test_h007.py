"""Automated contract, anti-leakage, non-greedy headroom, and structure-growth tests for H007."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from .core import GrowthCore
from .evaluator import Session
from .study import Oracle, P, collect_source_data, run_target_arm
from .world import World


def test_h007_learner_cannot_import_private_simulator():
    for name in ("core.py", "rivals.py", "study.py"):
        nodes = ast.walk(ast.parse(Path(__file__).with_name(name).read_bytes()))
        for n in nodes:
            if isinstance(n, ast.ImportFrom):
                assert not (n.module or "").endswith(("evaluator", "world"))
            elif isinstance(n, ast.Import):
                assert all(not a.name.endswith(("evaluator", "world")) for a in n.names)


def test_world_properties_nongreedy_headroom_and_w5c_spurious_corr():
    cfg = P["budget"]
    # W5_A: verify 3-step oracle beats 1-step greedy oracle across multiple roots (non-greedy headroom!)
    diffs = []
    for s in (771101, 771102, 771104):
        w = World(s, "W5_A", "C", cfg)
        o3 = np.mean([w.goal_oracle(i) >= 0.85 for i in range(cfg["goal_count"])])
        g1 = np.mean([w.goal_greedy_oracle(i)[1] for i in range(cfg["goal_count"])])
        diffs.append(o3 - g1)
    assert max(diffs) > 0.05

    # W5_C: strong observational correlation on passive menu (x0 ~= x1), broken on interventional holdout!
    wc = World(771301, "W5_C", "C", cfg)
    y_pass = wc.mean(wc.menus[:, :-1, :].reshape(-1, 3))[:, 0, :]  # (N, 4)
    y_int = wc.mean(wc.holdout)[:, 0, :]
    r_pass = abs(np.corrcoef(y_pass[:, 0], y_pass[:, 1])[0, 1])
    r_int = abs(np.corrcoef(y_int[:, 0], y_int[:, 1])[0, 1])
    assert r_pass > 0.80
    assert r_int < 0.65

    # W5_D: outputs 0,1 identifiable from masked sensor, outputs 2,3 unidentifiable!
    wd = World(771401, "W5_D", "C", cfg)
    z = wd.holdout
    z_vis = z.copy(); z_vis[:, 2] = 0.0
    ch_err = np.mean((wd.mean(z) - wd.mean(z_vis)) ** 2, axis=(0, 1))
    assert ch_err[0] < 1e-12 and ch_err[1] < 1e-12
    assert ch_err[2] > 0.08 and ch_err[3] > 0.08


def test_oracle_structure_forbidden_before_seal_and_per_stage_scoring(tmp_path):
    s = Session(dict(seed=771501, family="W5_E", stage="C", config=P["budget"], path=str(tmp_path)))
    assert "holdout" in s.entry()
    with pytest.raises(ValueError, match="missing forecast seal"):
        s.menu()
    with pytest.raises(ValueError, match="oracle_structure_diagnose forbidden"):
        s.oracle_structure_diagnose()


def test_growth_core_discovers_w5a_gate_and_rejects_w5f_outliers(tmp_path):
    torch.set_num_threads(1)
    with Oracle() as o:
        # W5_A: Core discovers conditional gate without hardcoded condition rules & causal ablations work!
        rows_a, hold_a = collect_source_data(o, tmp_path / "src_a", 771103, "W5_A", 77991)
        gc_a = GrowthCore(77991, "test-w5a", P["growth_bounds"], arm="GROWTH_FULL")
        gc_a.learn_source("A", rows_a["A"])
        gc_a.learn_source("B", rows_a["B"])
        res_a = run_target_arm(
            o, tmp_path / "tgt_a", gc_a, 771103, "W5_A", "GROWTH_FULL", {}, 77991, hold_a,
            run_causal_views=True, run_oracle_diag=True, run_greedy_compare=True,
        )
        c36 = res_a["evaluation"]["scores"]["36"]
        assert c36["selected"] == c36["RESTORE_ORIGINAL"]
        assert len([n for n in res_a["dependency_graph"]["nodes"] if n["kind"] == "REGIME_GATE" and n["status"] == "APPROVED"]) >= 1
        assert c36["selected"]["mse"] < c36["REMOVE_NODE"]["mse"]
        assert c36["selected"]["mse"] < c36["PERTURB_SEMANTICS"]["mse"]

        # W5_F: Transient outlier noise must NOT trigger spurious gate growth or false revision!
        rows_f, hold_f = collect_source_data(o, tmp_path / "src_f", 771601, "W5_F", 77992)
        gc_f = GrowthCore(77992, "test-w5f", P["growth_bounds"], arm="GROWTH_FULL")
        gc_f.learn_source("A", rows_f["A"])
        gc_f.learn_source("B", rows_f["B"])
        res_f = run_target_arm(
            o, tmp_path / "tgt_f", gc_f, 771601, "W5_F", "GROWTH_FULL", {}, 77992, hold_f,
            run_causal_views=True, run_oracle_diag=True,
        )
        approved_gates_f = [n for n in res_f["dependency_graph"]["nodes"] if n["kind"] == "REGIME_GATE" and n["status"] == "APPROVED"]
        assert len(approved_gates_f) == 0
        assert len(res_f["revision_events"]) == 0


def test_shared_factor_spurious_rejection_identifiability_and_selective_revision(tmp_path):
    torch.set_num_threads(1)
    with Oracle() as o:
        # W5_B: Exact recovery of secret 3-output shared factor
        rows_b, hold_b = collect_source_data(o, tmp_path / "src_b", 771201, "W5_B", 77993)
        gc_b = GrowthCore(77993, "test-w5b", P["growth_bounds"], arm="GROWTH_FULL")
        gc_b.learn_source("A", rows_b["A"])
        gc_b.learn_source("B", rows_b["B"])
        res_b = run_target_arm(o, tmp_path / "tgt_b", gc_b, 771201, "W5_B", "GROWTH_FULL", {}, 77993, hold_b, run_causal_views=True, run_oracle_diag=True)
        sh_b = [n for n in res_b["dependency_graph"]["nodes"] if n["kind"] == "SHARED_FACTOR" and n["status"] == "APPROVED"]
        assert len(sh_b) == 1
        assert sorted(sh_b[0]["connected_outputs"]) == sorted(res_b["oracle_structure"]["true_metadata"]["shared_subset"])

        # W5_C: Spurious observational correlation must NOT produce approved shared factor!
        rows_c, hold_c = collect_source_data(o, tmp_path / "src_c", 771301, "W5_C", 77994)
        gc_c = GrowthCore(77994, "test-w5c", P["growth_bounds"], arm="GROWTH_FULL")
        gc_c.learn_source("A", rows_c["A"])
        gc_c.learn_source("B", rows_c["B"])
        res_c = run_target_arm(o, tmp_path / "tgt_c", gc_c, 771301, "W5_C", "GROWTH_FULL", {}, 77994, hold_c)
        sh_c = [n for n in res_c["dependency_graph"]["nodes"] if n["kind"] == "SHARED_FACTOR" and n["status"] == "APPROVED"]
        assert len(sh_c) == 0

        # W5_D: Selective per-channel abstention ONLY on unidentifiable outputs 2,3!
        rows_d, hold_d = collect_source_data(o, tmp_path / "src_d", 771401, "W5_D", 77995)
        gc_d = GrowthCore(77995, "test-w5d", P["growth_bounds"], arm="GROWTH_FULL")
        gc_d.learn_source("A", rows_d["A"])
        gc_d.learn_source("B", rows_d["B"])
        res_d = run_target_arm(o, tmp_path / "tgt_d", gc_d, 771401, "W5_D", "GROWTH_FULL", {}, 77995, hold_d)
        assert res_d["dependency_graph"]["channel_abstain"] == [False, False, True, True]

        # W5_E: Shared-factor shift vs private-branch shift selective revision & Source A retention!
        for seed_e, exp_type in ((771501, "REVISE_SHARED_FACTOR_NODE"), (771502, "REVISE_PRIVATE_BRANCH_ONLY")):
            rows_e, hold_e = collect_source_data(o, tmp_path / f"src_e_{seed_e}", seed_e, "W5_E", 77996 + seed_e % 10)
            gc_e = GrowthCore(77996 + seed_e % 10, f"test-w5e-{seed_e}", P["growth_bounds"], arm="GROWTH_FULL")
            gc_e.learn_source("A", rows_e["A"])
            gc_e.learn_source("B", rows_e["B"])
            res_e = run_target_arm(o, tmp_path / f"tgt_e_{seed_e}", gc_e, seed_e, "W5_E", "GROWTH_FULL", {}, 77996 + seed_e % 10, hold_e)
            rev_types = [ev["type"] for ev in res_e["revision_events"]]
            assert exp_type in rev_types
            assert res_e["evaluation"]["retention"]["A"]["mse"] < 0.03
