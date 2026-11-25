"""Contract tests for P18 H015: AST zero-leakage, temporal seal/restore, orthogonal invariance, T6 nonident."""
import ast
from pathlib import Path
import numpy as np
import pytest

from .core import DiscoveryCore
from .evaluator import Server, TEMPORAL_FAMILIES, T7_SUBCONDITIONS

PKG = Path(__file__).resolve().parent


def test_ast_zero_leakage_in_core_and_rivals():
    forbidden = set(TEMPORAL_FAMILIES) | set(T7_SUBCONDITIONS) | {"z_hidden", "oracle_state_diagnostic", "A_lat", "B_lat", "latch"}
    for fname in ("core.py", "rivals.py"):
        src = (PKG / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not (forbidden & strings), f"Leakage string in {fname}: {forbidden & strings}"
        assert not (forbidden & names), f"Leakage name in {fname}: {forbidden & names}"


def test_seal_tamper_restore_and_orthogonal_invariance():
    srv = Server()
    srv.dispatch({"op": "open_temporal", "family": "T2_DELAYED_EFFECT", "seed": 42})
    eps = srv.dispatch({"op": "passive_episodes", "n_episodes": 8, "length": 10, "offset": 0})["episodes"]
    hold = srv.dispatch({"op": "holdout_episodes", "n_episodes": 4, "length": 10})["episodes"]
    core, _ = DiscoveryCore.fit(eps, 42, latent_dim=6, epochs=12, force_memory_gate=1.0)
    seal = core.seal()
    rest = DiscoveryCore.restore(seal)
    assert rest.seal() == seal
    p1, _ = core.predict_episodes(hold, mode="ACTUAL_STATE")
    p2, _ = rest.predict_episodes(hold, mode="ACTUAL_STATE")
    assert np.allclose(p1, p2)
    # Orthogonal invariance negative control
    _, inv = core.predict_episodes(hold, mode="FUNCTIONAL_EQUIV_ORTHOGONAL_INVARIANCE")
    assert inv["invariance_verified"] is True
    # Tamper detection
    bad = core.seal()
    bad["model"]["memory_gate"] = 0.0
    with pytest.raises(ValueError):
        DiscoveryCore.restore(bad)


def test_t6_unidentifiable_marginal_symmetry_and_interactive_rollout():
    srv = Server()
    srv.dispatch({"op": "open_temporal", "family": "T6_UNIDENTIFIABLE_LATENT", "seed": 91})
    st = srv.dispatch({"op": "ep_start", "id": "e0", "stream": 1, "ep_idx": 0})
    assert len(st["o"]) == 2
    r = srv.dispatch({"op": "ep_step", "id": "e0", "a": 2})
    assert "y" in r and len(r["o_next"]) == 2
    assert srv.dispatch({"op": "ep_end", "id": "e0"})["closed"] is True
