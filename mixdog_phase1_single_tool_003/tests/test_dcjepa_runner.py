import json
from math import log
from types import SimpleNamespace

import numpy as np
import pytest

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool_003.experiments import run_dcjepa as run


@pytest.mark.parametrize(("lo", "hi", "expected"), [
    (-0.50, -0.30, "SUPPORTED"),
    (-0.20, -0.10, "PRACTICAL_BENEFIT_EXCLUDED"),
    (-0.30, -0.20, "INCONCLUSIVE"),
    (-0.30, log(0.80), "INCONCLUSIVE"),
    (log(0.80), 0.05, "INCONCLUSIVE"),
])
def test_three_way_decision(lo, hi, expected):
    assert run.three_way_decision(lo, hi) == expected


def contrast_rows(values):
    return [{"root": i, "arms": {"candidate": {"log_1_minus_r2": -2 + d},
                                "control": {"log_1_minus_r2": -2}}}
            for i, d in enumerate(values)]


def test_disagreeing_paired_t_and_studentized_bootstrap_are_inconclusive():
    rows = contrast_rows([-0.60 + 0.001 * i for i in range(23)] + [1.40])
    result = run.paired_contrast(rows, "candidate", "control")
    assert result["paired_t_verdict"] == "SUPPORTED"
    assert result["bootstrap_t_ci95"][1] > log(0.80)
    assert result["bootstrap_t_verdict"] == result["decision"] == "INCONCLUSIVE"
    assert result == run.paired_contrast(rows, "candidate", "control")


@pytest.mark.parametrize(("center", "expected"), [
    (-0.6, "SUPPORTED"), (0.0, "PRACTICAL_BENEFIT_EXCLUDED"),
])
def test_agreeing_intervals_issue_the_rule_a_verdict(center, expected):
    rows = contrast_rows([center + 0.003 * (i - 12) for i in range(24)])
    result = run.paired_contrast(rows, "candidate", "control")
    assert result["paired_t_verdict"] == result["bootstrap_t_verdict"] == result["decision"] == expected


def test_missing_seed_computes_exclusion_and_inconclusive_never_supported():
    rows_excluded = contrast_rows([0.0 + 0.003 * (i - 12) for i in range(24)])
    rows_excluded[1]["arms"]["candidate"] = {"status": "UNAVAILABLE", "reason": "test"}
    c_excl = run.paired_contrast(rows_excluded, "candidate", "control")
    assert c_excl["paired_log_ratios"][1] is None
    assert c_excl["missing_seeds"] == [1]
    assert c_excl["n_available"] == 23
    assert c_excl["decision"] == "PRACTICAL_BENEFIT_EXCLUDED"

    rows_supp = contrast_rows([-0.6 + 0.003 * (i - 12) for i in range(24)])
    del rows_supp[1]["arms"]["candidate"]
    c_supp = run.paired_contrast(rows_supp, "candidate", "control")
    assert c_supp["paired_t_verdict"] == "SUPPORTED"
    assert c_supp["bootstrap_t_verdict"] == "SUPPORTED"
    assert c_supp["decision"] == "INCONCLUSIVE"

    rows_few = contrast_rows([-0.6, -0.7])
    del rows_few[0]["arms"]["candidate"]
    c_few = run.paired_contrast(rows_few, "candidate", "control")
    assert c_few["paired_t_ci95"] is None and c_few["bootstrap_t_ci95"] is None
    assert c_few["decision"] == "INCONCLUSIVE"


def test_hn2_confirmation_decision_requires_all_24_primary_seeds():
    def make_rows(roots, diff_a, diff_b):
        return [{
            "root": root,
            "arms": {
                "trained_scalar": {"log_1_minus_r2": -2.0 + diff_a + 0.003 * (i - 12)},
                "trained_pool_B2": {"log_1_minus_r2": -1.8},
                "untrained_pool_B2": {"log_1_minus_r2": -2.0},
                "rc128_B2": {"log_1_minus_r2": -2.0 + (diff_a - diff_b)},
            },
        } for i, root in enumerate(roots)]

    full_rows = make_rows(run.CONFIRMATION_ROOTS, -0.6, -0.6)
    full_outcome = run.confirmation_decision(full_rows, "trained_scalar")
    assert full_outcome["n_available_primary"] == 24
    assert full_outcome["missing_primary_seeds"] == []
    assert full_outcome["decision"] == "SUPPORTED"

    partial_rows = make_rows(run.CONFIRMATION_ROOTS[:-1], -0.6, -0.6)
    partial_outcome = run.confirmation_decision(partial_rows, "trained_scalar")
    assert partial_outcome["n_available_primary"] == 23
    assert partial_outcome["missing_primary_seeds"] == [run.CONFIRMATION_ROOTS[-1]]
    assert partial_outcome["decision"] == "INCONCLUSIVE"

    unavail_rows = make_rows(run.CONFIRMATION_ROOTS, 0.0, -0.6)
    unavail_rows[0]["arms"]["trained_scalar"] = {"status": "UNAVAILABLE", "reason": "b2_failed"}
    excl_outcome = run.confirmation_decision(unavail_rows, "trained_scalar")
    assert excl_outcome["n_available_primary"] == 23
    assert excl_outcome["decision"] == "PRACTICAL_BENEFIT_EXCLUDED"


def test_each_start_offers_step_zero_and_preserves_checkpoints_before_failure():
    candidates = []
    updates = []

    def start(name, failure_step):
        def update(step):
            updates.append((name, step))
            return step != failure_step

        return run.run_start_steps(update, lambda step: candidates.append((name, step)))

    assert start("warm", 26) == 26
    assert start("random", 1) == 1
    assert candidates == [("warm", 0), ("warm", 25), ("random", 0)]
    assert updates == [("warm", step) for step in range(1, 27)] + [("random", 1)]


def test_cosine_lr_uses_initial_and_terminal_rates():
    assert run.cosine_lr(0.001, 1) == pytest.approx(0.001)
    assert run.cosine_lr(0.001, 400) == pytest.approx(0.0001)
    assert 0.0001 < run.cosine_lr(0.001, 201) < run.cosine_lr(0.001, 200) < 0.001


def test_a2_checks_larger_primary_contrast_variance_without_using_cert():
    rows = []
    for i in range(12):
        scores = {"trained_scalar": -2.2, "trained_pool_B2": -1.9,
                  "untrained_pool_B2": -1.75 + (i - 6) * 0.003,
                  "rc128_B2": -1.75 + (-1)**i * 0.355}
        rows.append({"root": 2302106 + i, "fit_status": "FITTED", "arms": {
            name: {"log_1_minus_r2": score, "report_only": {"D_cert_B2_gate": {"approved": name != "trained_scalar"}}}
            for name, score in scores.items()
        }})
    result = run.pilot_decision(rows)
    assert result["primary_arm"] == "trained_scalar"
    assert result["contrasts"]["untrained_pool_B2"]["sd_log"] < 0.35
    assert result["contrasts"]["rc128_B2"]["sd_log"] > 0.35
    assert result["halt"]
    rows[0]["fit_status"] = "FAILED"
    assert run.pilot_decision(rows)["failed_seeds"] == [2302106]


@pytest.mark.parametrize(("a", "b", "expected"), [
    (run.SUPPORTED, run.SUPPORTED, run.SUPPORTED),
    (run.SUPPORTED, run.INCONCLUSIVE, run.INCONCLUSIVE),
    (run.INCONCLUSIVE, run.INCONCLUSIVE, run.INCONCLUSIVE),
    (run.EXCLUDED, run.SUPPORTED, run.EXCLUDED),
    (run.INCONCLUSIVE, run.EXCLUDED, run.EXCLUDED),
])
def test_intersection_union(a, b, expected):
    assert run.intersection_union(a, b) == expected


@pytest.mark.parametrize(("phase", "entry", "args"), [
    ("A", run.phase_a, (None, None)),
    ("B", run.phase_b, (None, None)),
    ("SMOKE", run.gradient_smoke, ()),
])
def test_each_gradient_entry_stays_locked_without_its_own_approval(tmp_path, monkeypatch, phase, entry, args):
    registration = tmp_path / "registration.json"
    other_phases = set(("A", "B", "SMOKE")) - {phase}
    registration.write_text(json.dumps({"paths": {"G-MIXDOG-07": {"status": "APPROVED", "phases": {
        p: {"status": "APPROVED", "approved_budget_cpu_h": 1} for p in other_phases
    }}}}), encoding="utf-8")
    monkeypatch.setattr(run, "REGISTRATION", registration)
    with pytest.raises(PermissionError):
        entry(*args)


def test_stage_caps_stop_work_at_step_or_cpu_boundary(monkeypatch):
    monkeypatch.setattr(run, "process_time", lambda: 4)
    budget = run.StepBudget("A2", 2, 5, 20, 0, backward_passes=2)
    with pytest.raises(RuntimeError, match="step cap"):
        budget.check(step=True)
    monkeypatch.setattr(run, "process_time", lambda: 5)
    with pytest.raises(RuntimeError, match="CPU cap"):
        budget.check()


def test_training_worker_cannot_use_a_stage_budget_as_approval(tmp_path, monkeypatch):
    registration = tmp_path / "registration.json"
    registration.write_text('{"paths": {}}', encoding="utf-8")
    monkeypatch.setattr(run, "REGISTRATION", registration)
    budget = run.StepBudget("A1", 1, 1, 2, 0)
    with pytest.raises(PermissionError):
        run._fit_encoder(2302100, None, None, None, 1, budget, None)


def test_sweep_refuses_extra_repeated_coordinates(tmp_path):
    spec = {"base": {"lambda_nce": 0.5, "tau": 0.25, "weight_decay": 1e-4, "learning_rate": 1e-3},
            "sweep": {"lambda_nce": [0.25, 1, 1], "tau": [0.125, 0.5],
                      "weight_decay": [1e-5, 1e-3], "learning_rate": [3e-4]}}
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="distinct alternatives"):
        run.read_sweep(path)


def test_scoring_path_uses_train_gauge_and_rolls_out_from_initial_observation():
    rng = np.random.default_rng(18)

    def episodes(n, horizon, initial_center):
        actions = rng.integers(2, size=(n, horizon))
        z = np.empty((n, horizon + 1))
        z[:, 0] = rng.normal(initial_center, 1, n)
        for i, a in enumerate(actions.T):
            z[:, i + 1] = np.where(a == 0, 0.9 * z[:, i] + 0.4, 1.2 * z[:, i] - 0.6)
        return SimpleNamespace(batch=EpisodeBatch(z[..., None], actions, 2), canonical_u=1.7 * z - 0.2)

    train = episodes(48, 5, 0)
    select, cert = (episodes(20, 5, 0) for _ in range(2))
    eval_id, eval_ood = episodes(16, 8, 1), episodes(16, 5, -1)
    results = run.score_arm(lambda obs: obs[..., 0], train, select, cert, eval_id, eval_ood)
    assert results["eval_id_abs_corr"] == pytest.approx(1)
    assert results["eval_id_k5_nmse"] < 1e-8
    assert results["eval_ood_k5_nmse"] < 1e-8
    assert results["report_only"]["D_cert_B2_gate"]["approved"]


def test_seed_constants_match_e025():
    assert run.BOOTSTRAP_SEED == 2302198
    assert run.DECISION_PROTOCOL["bootstrap_seed"] == 2302198
    assert run.RC128_CONV_SEED == 2309901


def test_run_marker_and_output_reservation(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(run, "RESULTS_DIR", results_dir)
    spec_v1 = {"status": "APPROVED", "approved_budget_cpu_h": 0.5, "id": "r1"}
    marker, h1 = run.check_run_marker("A", spec_v1)
    run.claim_run_marker(marker, "A", h1)
    assert marker.exists()
    assert json.loads(marker.read_text(encoding="utf-8"))["approval_sha256"] == h1
    with pytest.raises(PermissionError, match="already been used"):
        run.check_run_marker("A", spec_v1)

    spec_v2 = {"status": "APPROVED", "approved_budget_cpu_h": 0.5, "id": "r2"}
    marker2, h2 = run.check_run_marker("A", spec_v2)
    assert h1 != h2 and not marker2.exists()

    out = tmp_path / "out.json"
    run.reserve_output(out, {"status": "RUNNING"})
    with pytest.raises(FileExistsError):
        run.reserve_output(out, {"status": "RUNNING"})


def test_phase_a_persists_a2_before_a3_and_continues_after_a3_failure(tmp_path, monkeypatch):
    from hashlib import sha256

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    sweep = tmp_path / "sweep.json"
    sweep_bytes = json.dumps({
        "base": {"lambda_nce": 0.5, "tau": 0.25, "weight_decay": 1e-4, "learning_rate": 1e-3},
        "sweep": {"lambda_nce": [0.25, 1.0], "tau": [0.125, 0.5],
                  "weight_decay": [1e-5, 1e-3], "learning_rate": [3e-4]},
    }).encode("utf-8")
    sweep.write_bytes(sweep_bytes)
    sweep_hash = sha256(sweep_bytes).hexdigest()
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"paths": {"G-MIXDOG-07": {"phases": {
        "A": {"status": "APPROVED", "approved_budget_cpu_h": 1.0, "sweep_sha256": sweep_hash}
    }}}}), encoding="utf-8")
    out = results_dir / "phase_a.json"

    monkeypatch.setattr(run, "REGISTRATION", reg)
    monkeypatch.setattr(run, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(run, "choose_config", lambda cfgs, b: {"candidates": [], "winner": vars(cfgs[0])})
    monkeypatch.setattr(run, "retina_world", lambda root, pool_episodes=180: None)
    monkeypatch.setattr(run, "sanity_world", lambda root, key: SimpleNamespace(train=None, eval_id=None, eval_ood=None))

    a2_written_before_a3 = []

    def fake_trained_seed(root, cfg, starts, b, world, checkpoint=None):
        if b.stage == "A3_sanity" and root == run.A3_SANITY_ROOTS[0]:
            a2_written_before_a3.append(json.loads(out.read_text(encoding="utf-8"))["frozen_config"])
            raise RuntimeError("simulated sanity failure")
        return {
            "root": root,
            "fit_status": "FITTED",
            "arms": {
                "trained_scalar": {"log_1_minus_r2": -2.3},
                "trained_pool_B2": {"log_1_minus_r2": -2.0},
                "untrained_pool_B2": {"log_1_minus_r2": -1.7},
                "rc128_B2": {"log_1_minus_r2": -1.8},
            },
        }

    monkeypatch.setattr(run, "trained_seed", fake_trained_seed)
    run.phase_a(sweep, out)

    assert a2_written_before_a3 and a2_written_before_a3[0]["primary_arm"] == "trained_scalar"
    final = json.loads(out.read_text(encoding="utf-8"))
    assert final["provenance"]["source_sha256"]
    assert final["sweep_sha256"] == sweep_hash
    assert final["A2"]["primary_arm"] == "trained_scalar"
    assert [s["stage"] for s in final["stages"]] == ["A1", "A2", "A3_sanity", "A3_ablations", "A3_n432"]
    assert final["stages"][2]["status"] == "FAILED"
    assert "simulated sanity failure" in final["stages"][2]["error"]
    assert final["stages"][3]["status"] == "COMPLETED"
    assert final["stages"][4]["status"] == "COMPLETED"
    assert (results_dir / "phase_a_stages" / "A2_decision.json").exists()


def test_phase_a_refuses_mismatched_or_missing_sweep_sha256(tmp_path, monkeypatch):
    from hashlib import sha256

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    sweep = tmp_path / "sweep.json"
    sweep_bytes = json.dumps({
        "base": {"lambda_nce": 0.5, "tau": 0.25, "weight_decay": 1e-4, "learning_rate": 1e-3},
        "sweep": {"lambda_nce": [0.25, 1.0], "tau": [0.125, 0.5],
                  "weight_decay": [1e-5, 1e-3], "learning_rate": [3e-4]},
    }).encode("utf-8")
    sweep.write_bytes(sweep_bytes)
    out = results_dir / "phase_a.json"
    reg = tmp_path / "reg.json"
    monkeypatch.setattr(run, "REGISTRATION", reg)
    monkeypatch.setattr(run, "RESULTS_DIR", results_dir)

    for bad_entry in (
        {"status": "APPROVED", "approved_budget_cpu_h": 1.0},
        {"status": "APPROVED", "approved_budget_cpu_h": 1.0, "sweep_sha256": "0" * 64},
    ):
        reg.write_text(json.dumps({"paths": {"G-MIXDOG-07": {"phases": {"A": bad_entry}}}}), encoding="utf-8")
        with pytest.raises(PermissionError, match="sweep SHA-256"):
            run.phase_a(sweep, out)
        assert not out.exists()
        assert list(results_dir.glob("*.run_marker.json")) == []

    # Matching sweep hash succeeds even after previous mismatch attempts.
    reg.write_text(json.dumps({"paths": {"G-MIXDOG-07": {"phases": {
        "A": {"status": "APPROVED", "approved_budget_cpu_h": 1.0,
              "sweep_sha256": sha256(sweep_bytes).hexdigest()}
    }}}}), encoding="utf-8")
    monkeypatch.setattr(run, "choose_config", lambda cfgs, b: {"candidates": [], "winner": None})
    run.phase_a(sweep, out)
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "COMPLETED"


def test_leftover_folders_refused_before_claiming_run_marker(tmp_path, monkeypatch):
    from hashlib import sha256

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(run, "RESULTS_DIR", results_dir)

    sweep = tmp_path / "sweep.json"
    sweep_bytes = json.dumps({
        "base": {"lambda_nce": 0.5, "tau": 0.25, "weight_decay": 1e-4, "learning_rate": 1e-3},
        "sweep": {"lambda_nce": [0.25, 1.0], "tau": [0.125, 0.5],
                  "weight_decay": [1e-5, 1e-3], "learning_rate": [3e-4]},
    }).encode("utf-8")
    sweep.write_bytes(sweep_bytes)

    frozen = tmp_path / "frozen.json"
    frozen_bytes = json.dumps({
        "path_id": run.PATH_ID,
        "phase": "A",
        "A2": {"halt": False},
        "frozen_config": {
            "primary_arm": "trained_scalar",
            "training": {"lambda_nce": 0.5, "tau": 0.25, "weight_decay": 1e-4, "learning_rate": 1e-3,
                         "channels": 32, "state_mode": "ep_ac", "k_roll": 3},
        },
    }).encode("utf-8")
    frozen.write_bytes(frozen_bytes)

    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"paths": {"G-MIXDOG-07": {"phases": {
        "A": {"status": "APPROVED", "approved_budget_cpu_h": 1.0, "sweep_sha256": sha256(sweep_bytes).hexdigest()},
        "B": {"status": "APPROVED", "approved_budget_cpu_h": 1.0, "frozen_config_sha256": sha256(frozen_bytes).hexdigest()},
    }}}}), encoding="utf-8")
    monkeypatch.setattr(run, "REGISTRATION", reg)

    out_a = results_dir / "phase_a.json"
    for folder_name in ("phase_a_stages", "phase_a_checkpoints"):
        folder = results_dir / folder_name
        folder.mkdir()
        with pytest.raises(FileExistsError):
            run.phase_a(sweep, out_a)
        assert not out_a.exists()
        assert list(results_dir.glob("*.run_marker.json")) == []
        folder.rmdir()

    out_b = results_dir / "phase_b.json"
    for folder_name in ("phase_b_seeds", "phase_b_checkpoints"):
        folder = results_dir / folder_name
        folder.mkdir()
        with pytest.raises(FileExistsError):
            run.phase_b(frozen, out_b)
        assert not out_b.exists()
        assert list(results_dir.glob("*.run_marker.json")) == []
        folder.rmdir()


def test_phase_b_persists_per_seed_and_stops_on_cap(tmp_path, monkeypatch):
    from hashlib import sha256

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    frozen = tmp_path / "frozen.json"
    frozen_payload = json.dumps({
        "path_id": run.PATH_ID,
        "phase": "A",
        "A2": {"halt": False},
        "frozen_config": {
            "primary_arm": "trained_scalar",
            "training": {"lambda_nce": 0.5, "tau": 0.25, "weight_decay": 1e-4, "learning_rate": 1e-3,
                         "channels": 32, "state_mode": "ep_ac", "k_roll": 3},
        },
    }).encode("utf-8")
    frozen.write_bytes(frozen_payload)
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"paths": {"G-MIXDOG-07": {"phases": {
        "B": {"status": "APPROVED", "approved_budget_cpu_h": 1.0,
              "frozen_config_sha256": sha256(frozen_payload).hexdigest()}
    }}}}), encoding="utf-8")
    out = results_dir / "phase_b.json"

    monkeypatch.setattr(run, "REGISTRATION", reg)
    monkeypatch.setattr(run, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(run, "retina_world", lambda root, pool_episodes=180: None)

    def fake_trained_seed(root, cfg, starts, b, world, checkpoint=None):
        if root == run.CONFIRMATION_ROOTS[2]:
            raise run.BudgetExceeded("B: CPU cap reached")
        arms = {
            "trained_scalar": {"log_1_minus_r2": -2.5},
            "trained_pool_B2": ({"status": "UNAVAILABLE", "reason": "ArmUnavailable: test"}
                                if root == run.CONFIRMATION_ROOTS[0] else {"log_1_minus_r2": -2.1}),
            "untrained_pool_B2": {"log_1_minus_r2": -1.8},
            "rc128_B2": {"log_1_minus_r2": -1.9},
        }
        return {"root": root, "fit_status": "FITTED", "arms": arms}

    monkeypatch.setattr(run, "trained_seed", fake_trained_seed)
    with pytest.raises(RuntimeError, match="CPU cap reached"):
        run.phase_b(frozen, out)

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["status"] == "FAILED"
    assert saved["n_available_primary"] == 2
    assert len(saved["per_seed"]) == 2
    assert saved["per_seed"][0]["arms"]["trained_pool_B2"]["status"] == "UNAVAILABLE"
    assert saved["decision"] == "INCONCLUSIVE"
    assert (results_dir / "phase_b_seeds" / f"{run.CONFIRMATION_ROOTS[0]}.json").exists()
    assert (results_dir / "phase_b_seeds" / f"{run.CONFIRMATION_ROOTS[1]}.json").exists()


def test_trained_seed_marks_unavailable_arm_and_continues(monkeypatch):
    train_batch = SimpleNamespace(obs=np.zeros((2, 3, 12)), actions=np.zeros((2, 2), dtype=int), n_actions=2)
    world = (SimpleNamespace(batch=train_batch), SimpleNamespace(), SimpleNamespace())
    monkeypatch.setattr(run, "split_episodes", lambda w: (world[0], world[0], world[0]))
    monkeypatch.setattr(run, "control_encoders", lambda r, tr, ch: (None, {"untrained_pool_B2": lambda obs: obs}))
    dummy_model = SimpleNamespace(raw=lambda x: x, pool=lambda x: x, state_dict=lambda: {})
    monkeypatch.setattr(run, "_fit_encoder", lambda *a: (dummy_model, {"fit_status": "FITTED", "failure_events": []}))

    def fake_pooled_b2(tr, pool):
        raise run.ArmUnavailable("B2 coordinate unavailable: singular")

    def fake_score(encode, *a):
        return {"log_1_minus_r2": -2.0}

    monkeypatch.setattr(run, "pooled_b2", fake_pooled_b2)
    monkeypatch.setattr(run, "score_arm", fake_score)
    budget = run.StepBudget("B", 10, 10, 1e18, 0)
    row = run.trained_seed(2302001, run.Config(0.5, 0.25, 1e-4, 1e-3), 1, budget, world)
    assert row["arms"]["trained_pool_B2"]["status"] == "UNAVAILABLE"
    assert row["arms"]["trained_scalar"]["log_1_minus_r2"] == -2.0
    assert row["arms"]["untrained_pool_B2"]["log_1_minus_r2"] == -2.0


@pytest.mark.parametrize("failing_control_idx", [0, 1])
def test_control_b2_failure_marks_control_unavailable_and_continues(monkeypatch, failing_control_idx):
    train_batch = SimpleNamespace(obs=np.zeros((2, 3, 12)), actions=np.zeros((2, 2), dtype=int), n_actions=2)
    world = (SimpleNamespace(batch=train_batch), SimpleNamespace(), SimpleNamespace())
    monkeypatch.setattr(run, "split_episodes", lambda w: (world[0], world[0], world[0]))
    dummy_model = SimpleNamespace(raw=lambda x: x, pool=lambda x: x, state_dict=lambda: {})
    seen_b2 = []

    def fake_fit(root, tr, sel, cfg, starts, budget, b2):
        seen_b2.append(b2)
        return dummy_model, {"fit_status": "FITTED", "failure_events": []}

    monkeypatch.setattr(run, "_fit_encoder", fake_fit)
    calls = {"n": 0}

    def fake_pooled_b2(tr, pool):
        idx = calls["n"]
        calls["n"] += 1
        if idx == failing_control_idx:
            raise run.ArmUnavailable("control B2 singular")
        return SimpleNamespace(tag=idx), lambda obs: obs

    monkeypatch.setattr(run, "pooled_b2", fake_pooled_b2)
    monkeypatch.setattr(run, "score_arm", lambda encode, *a: {"log_1_minus_r2": -2.0})
    budget = run.StepBudget("B", 10, 10, 1e18, 0)
    row = run.trained_seed(2302001, run.Config(0.5, 0.25, 1e-4, 1e-3), 1, budget, world)

    failing_name = run.CONTROLS[failing_control_idx]
    other_name = run.CONTROLS[1 - failing_control_idx]
    assert row["arms"][failing_name]["status"] == "UNAVAILABLE"
    assert "control B2 singular" in row["arms"][failing_name]["reason"]
    assert row["arms"][other_name]["log_1_minus_r2"] == -2.0
    assert row["arms"]["trained_scalar"]["log_1_minus_r2"] == -2.0
    assert row["arms"]["trained_pool_B2"]["log_1_minus_r2"] == -2.0
    assert (seen_b2[0] is None) == (failing_control_idx == 0)


def test_cpu_caps_use_measured_maxima():
    assert run.FWD_CPU_SECONDS == {32: 0.0087890625, 128: 0.03515625}
    assert run.D_SELECT_CPU_SECONDS == 0.318
    assert run.phase_a_caps(32) == {
        "A1": (21600, 1355),
        "A2": (9600, 525),
        "A3_sanity": (6400, 335),
        "A3_ablations": (4800, 275),
        "A3_n432": (1600, 270),
    }
    assert run.phase_a_caps(128) == {
        "A1": (21600, 1355),
        "A2": (9600, 1535),
        "A3_sanity": (6400, 335),
        "A3_ablations": (4800, 275),
        "A3_n432": (1600, 270),
    }
    assert run.timed_stage_cap((2 * len(run.CONFIRMATION_ROOTS), run.FWD_CPU_SECONDS[32]), setup_cpu_seconds=120) == (19200, 1055)
    assert run.timed_stage_cap((2 * len(run.CONFIRMATION_ROOTS), run.FWD_CPU_SECONDS[128]), setup_cpu_seconds=120) == (19200, 3080)
