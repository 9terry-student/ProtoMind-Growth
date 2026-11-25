"""Contract tests for P18 H014: zero-leakage AST, full seal/restore, EVOI, STOP/ABSTAIN, capacity match."""
import ast
from pathlib import Path
import numpy as np
import pytest

from .core import (
    Warm,
    HypothesisCore,
    synthesize_hypotheses,
    fixed_matched_specs,
    random_matched_specs,
    score_queries,
    digest,
)
from .rivals import build_generic_model_ensemble
from .evaluator import Server, FAMILIES

PKG = Path(__file__).resolve().parent


def _fixture():
    rng = np.random.default_rng(123)
    rows = []
    for i in range(18):
        x = rng.uniform(-0.8, 0.8, 2)
        a = int(i % 3)
        y = [float(0.5 * np.tanh(x[0]) + 0.1 * a), float(0.4 * x[1])]
        xn = [float(0.6 * x[0]), float(0.6 * x[1])]
        rows.append({"x": x.tolist(), "a": a, "y": y, "x_next": xn})
    cal = [rows[i] | {"id": i} for i in range(4) for _ in range(3)]
    return rows, cal


def test_ast_zero_leakage_in_core_and_rivals():
    forbidden = set(FAMILIES) | {"z_hidden", "oracle_menu_truth", "truth", "base_law", "rot"}
    for fname in ("core.py", "rivals.py"):
        src = (PKG / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not (forbidden & strings), f"Leakage string in {fname}: {forbidden & strings}"
        assert not (forbidden & names), f"Leakage name in {fname}: {forbidden & names}"


def test_dynamic_synthesis_seal_tamper_and_restore():
    rows, cal = _fixture()
    warm = Warm.train(301, [rows[:6], rows[6:12], rows[12:]], cal, 4)
    # Create D probe with non-trivial residual
    probe = [dict(r, y=[r["y"][0] + 0.8 * (r["a"] == 2), r["y"][1]]) for r in rows[:6]]
    specs, diag = synthesize_hypotheses(warm, probe, max_k=4)
    assert len(specs) == 4
    c = HypothesisCore(warm, specs)
    assert c.online_param_count() <= 40
    for r in probe:
        c.update(r)
    sealed = c.seal()
    restored = HypothesisCore.restore(warm, sealed)
    assert restored.seal() == sealed
    tampered = c.seal()
    tampered["model"]["log_support"][0] += 0.1
    with pytest.raises(ValueError):
        HypothesisCore.restore(warm, tampered)


def test_matched_capacity_across_core_fixed_random_ensemble():
    rows, cal = _fixture()
    warm = Warm.train(302, [rows[:6], rows[6:12], rows[12:]], cal, 4)
    sp_dyn, _ = synthesize_hypotheses(warm, rows[:6], max_k=4)
    c_dyn = HypothesisCore(warm, sp_dyn)
    c_fix = HypothesisCore(warm, fixed_matched_specs(4))
    c_rnd = HypothesisCore(warm, random_matched_specs(np.random.default_rng(7), 4))
    c_ens = build_generic_model_ensemble(warm)
    for c in (c_dyn, c_fix, c_rnd, c_ens):
        assert len(c.specs) == 4
        assert c.online_param_count() <= 40


def test_evoi_stop_and_abstain_separation():
    rows, cal = _fixture()
    warm = Warm.train(303, [rows[:6], rows[6:12], rows[12:]], cal, 4)
    c = HypothesisCore(warm, fixed_matched_specs(4))
    for r in rows[:6]:
        c.update(r)
    menu = [{"id": i, "x": rows[i]["x"], "a": rows[i]["a"]} for i in range(6)]
    # With huge query cost, EVOI_STOP must emit STOP cleanly
    q_id, lock, _, _ = score_queries(c, menu, {}, "EVOI_STOP", ref_pool=menu, query_cost=10.0)
    assert q_id is None and lock["decision"] == "STOP"
    # With tiny query cost, EVOI_STOP selects a legal query
    q_id2, lock2, _, _ = score_queries(c, menu, {}, "EVOI_STOP", ref_pool=menu, query_cost=0.0)
    assert q_id2 is not None and lock2["decision"] == "QUERY"
    fc = c.forecast(menu)
    assert len(fc["abstain"]) == len(menu) and len(fc["scope_labels"]) == len(menu)


def test_evaluator_nonident_and_repeat_determinism():
    srv = Server()
    srv.dispatch({"op": "open", "family": "W14_G_STRUCT_NONIDENT", "seed": 50})
    r0 = srv.dispatch({"op": "query", "id": 3, "repeat": 0})["observation"]
    r1 = srv.dispatch({"op": "query", "id": 3, "repeat": 1})["observation"]
    r0_again = srv.dispatch({"op": "query", "id": 3, "repeat": 0})["observation"]
    assert r0 == r0_again and r0 != r1
    aud = srv.dispatch({"op": "audit_design"})
    assert aud["structurally_nonidentifiable"] is True
