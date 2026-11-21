"""Unit, Gate 0 statistical calibration, baseline fairness, and subprocess-IPC tests for P18-v7."""

from __future__ import annotations

import copy
from pathlib import Path
import random

import pytest

from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld, canonical_digest
from p18_v7.adversarial_nulls import AdversarialNullWorld
from p18_v7.core_v7_2 import (
    SelfInquiryCoreV7,
    deliver_question_v7,
    fit_joint_ols_threshold,
    group_invariant_t_evalue,
)
from p18_v7.core_worker_ipc_v7 import SubprocessCoreClientV7
from p18_v7.runner_v7 import audit_v7_core_no_leakage

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_DIRECTIVE_KEYS = {"needed_sides", "focus_sensor", "focus_cut", "interventions", "recommended_action"}


def test_v7_static_ast_no_leakage() -> None:
    for fname in ("p18_v7/core_v7_1.py", "p18_v7/core_v7_2.py"):
        audit = audit_v7_core_no_leakage(REPO_ROOT / fname)
        assert audit["clean"], f"AST leakage violation in {fname}: {audit['violations']}"


def test_v7_joint_ols_eliminates_slope_bias() -> None:
    rng = random.Random(20261122)
    rows = []
    # Strongly correlated x_t and x_s with true slope=0.85 and jump +-0.50
    for i in range(12):
        xs = -0.8 + 0.15 * i
        xt = 0.9 * xs + rng.gauss(0.0, 0.12)
        yt = 0.85 * xt + (0.50 if xs >= 0.0 else -0.50) + rng.gauss(0.0, 0.01)
        x = [0.0] * 6
        y = [0.0] * 6
        x[0], x[1], y[1] = xs, xt, yt
        rows.append((i, x, y))
    sl, ic, d = fit_joint_ols_threshold(rows, target=1, sensor=0, cut=0.0)
    assert abs(sl - 0.85) < 0.05, f"Joint OLS failed to recover slope 0.85: got {sl}"
    assert abs((d[1] - d[0]) - 1.0) < 0.08


def test_gate0_paired_w_cancels_exploratory_intercept_bias() -> None:
    """Under extreme fixed intercept bias 0.30 + 90/10 side imbalance, paired W_k stays valid."""
    rng = random.Random(999111)
    n_trials = 400
    rej = 0
    for _ in range(n_trials):
        lo_r, hi_r, ws = [], [], []
        hit = False
        for _step in range(30):
            side = 1 if rng.random() < 0.90 else 0
            r = 0.30 + rng.gauss(0.0, 0.35)
            (hi_r if side == 1 else lo_r).append(r)
            while len(ws) < min(len(lo_r), len(hi_r)):
                idx = len(ws)
                ws.append(hi_r[idx] - lo_r[idx])
            if len(ws) >= 3 and group_invariant_t_evalue(ws, tau=20.0) >= 100.0:
                hit = True
                break
        if hit:
            rej += 1
    assert rej <= 10, f"Paired W_k exceeded alpha=0.01 under intercept bias: {rej}/{n_trials}"


def test_v7_directive_free_and_h3_invariants() -> None:
    w = ProceduralInquiryWorld(940001, include_noise_trap=True, obs_noise_std=0.012)
    c = SelfInquiryCoreV7(w.WIDTH, w.ACTIONS)
    obs = w.reset(unbiased=False)
    for st in range(42):
        if st > 0 and st % 10 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st, generate=True)
        for q in p["questions"]:
            assert not FORBIDDEN_DIRECTIVE_KEYS.intersection(q.keys())
        e, _ = deliver_question_v7("A", p, st, w.WIDTH, w.ACTIONS)
        d = c.act(policy="A", draw=st % w.ACTIONS, effective=e)
        obs = w.step(d["action"])
        c.observe(obs)

    ckpt = c.checkpoint()
    form_diffs, c2_diffs, probes = 0, 0, 0
    for idx in range(20):
        po = w.reset(unbiased=(idx % 2 == 0))
        ca = SelfInquiryCoreV7.restore(copy.deepcopy(ckpt))
        pa = ca.prepare(po, step=42 + idx, generate=True)
        if pa["selected"] is None:
            continue
        probes += 1
        ea, _ = deliver_question_v7("A", pa, 42 + idx, w.WIDTH, w.ACTIONS)
        aa = ca.act(policy="A", draw=0, effective=ea)["action"]

        cf = SelfInquiryCoreV7.restore(copy.deepcopy(ckpt))
        pf = cf.prepare(po, step=42 + idx, generate=True)
        ef, _ = deliver_question_v7("A_FORM", pf, 42 + idx, w.WIDTH, w.ACTIONS)
        if cf.act(policy="A_FORM", draw=0, effective=ef)["action"] != aa:
            form_diffs += 1

        c2 = SelfInquiryCoreV7.restore(copy.deepcopy(ckpt))
        p2 = c2.prepare(po, step=42 + idx, generate=True)
        e2, st2 = deliver_question_v7("C2", p2, 42 + idx, w.WIDTH, w.ACTIONS)
        assert st2 == "PURE_HYP_CONTENT_PERTURBED"
        assert e2 is not None and ea is not None
        assert e2["target_action"] == ea["target_action"] and e2["target_sensor"] == ea["target_sensor"]
        if c2.act(policy="C2", draw=0, effective=e2)["action"] != aa:
            c2_diffs += 1

    assert probes >= 5
    assert form_diffs == 0
    assert c2_diffs > 0


def test_v7_h_strong_and_i_strong_do_not_starve_actions() -> None:
    for arm in ("H_STRONG", "I_STRONG"):
        w = ProceduralInquiryWorld(940002, include_noise_trap=True, obs_noise_std=0.012)
        c = SelfInquiryCoreV7(w.WIDTH, w.ACTIONS)
        obs = w.reset(unbiased=False)
        for st in range(115):
            if st > 0 and st % 10 == 0:
                obs = w.reset(unbiased=False)
            p = c.prepare(obs, step=st, generate=False)
            d = c.act(policy=arm, draw=st % w.ACTIONS, effective=None)
            obs = w.step(d["action"])
            c.observe(obs)
        # All non-noise actions (and at least 5 of 6 actions) must reach >= 6 samples!
        cnts = [sum(1 for row in c.samples if row[2] == a) for a in range(w.ACTIONS)]
        assert sum(1 for x in cnts if x >= 6) >= 5, f"{arm} starved actions: {cnts}"


def test_v7_h4_retrieval_and_relevance_judgment() -> None:
    c = SelfInquiryCoreV7(width=6, actions=6)
    c.knowledge["1:2"] = {
        "id": "H_s0", "kind": "threshold_split", "action": 1, "target": 2,
        "sensor": 0, "cut": 0.0, "delta": [-0.5, 0.5], "slope": 0.85, "intercept": 0.0,
        "status": "ACTIVE", "revision": 1,
    }
    c.knowledge["3:5"] = {
        "id": "H_s4", "kind": "threshold_split", "action": 3, "target": 5,
        "sensor": 4, "cut": 0.0, "delta": [-0.5, 0.5], "slope": 0.85, "intercept": 0.0,
        "status": "ACTIVE", "revision": 2,
    }
    ret, meta = c.retrieve_relevant_knowledge([2], mode="NORMAL")
    assert list(ret.keys()) == ["1:2"]
    assert meta["considered"] == 2 and meta["accepted"] == 1 and meta["rejected_irrelevant"] == 1
    assert c.retrieve_relevant_knowledge([2], mode="BLOCK")[0] == {}


def test_v7_subprocess_ipc_isolation_and_determinism() -> None:
    w1 = ProceduralInquiryWorld(940003, include_noise_trap=True, obs_noise_std=0.012)
    w2 = w1.clone()
    c1 = SelfInquiryCoreV7(w1.WIDTH, w1.ACTIONS)
    with SubprocessCoreClientV7(w2.WIDTH, w2.ACTIONS, core_version="v7_2") as client:
        mod = client.audit_modules()
        assert mod["isolated"] and not mod["forbidden_modules_loaded"]
        with pytest.raises(ValueError):
            client.call({"cmd": "prepare", "obs": [0.0] * 6, "step": 0, "hidden_laws": {}})
        obs1 = w1.reset(unbiased=False)
        obs2 = w2.reset(unbiased=False)
        for st in range(35):
            if st > 0 and st % 10 == 0:
                obs1 = w1.reset(unbiased=False)
                obs2 = w2.reset(unbiased=False)
            p1 = c1.prepare(obs1, step=st, generate=True)
            p2 = client.prepare(obs2, step=st, generate=True)
            e1, _ = deliver_question_v7("A", p1, st, w1.WIDTH, w1.ACTIONS)
            e2, _ = deliver_question_v7("A", p2, st, w2.WIDTH, w2.ACTIONS)
            d1 = c1.act(policy="A", draw=st % w1.ACTIONS, effective=e1)
            d2 = client.act(policy="A", draw=st % w2.ACTIONS, effective=e2)
            assert d1["action"] == d2["action"]
            obs1 = w1.step(d1["action"])
            obs2 = w2.step(d2["action"])
            c1.observe(obs1)
            client.observe(obs2)
        assert canonical_digest(c1.checkpoint()) == canonical_digest(client.checkpoint())


def test_v7_adversarial_heteroscedastic_zero_fp() -> None:
    w = AdversarialNullWorld(940101, "ADV_HETEROSCEDASTIC")
    c = SelfInquiryCoreV7(w.WIDTH, w.ACTIONS)
    obs = w.reset()
    for st in range(100):
        if st > 0 and st % 10 == 0:
            obs = w.reset()
        p = c.prepare(obs, step=st, generate=True)
        e, _ = deliver_question_v7("A", p, st, w.WIDTH, w.ACTIONS)
        d = c.act(policy="A", draw=st % w.ACTIONS, effective=e)
        obs = w.step(d["action"])
        c.observe(obs)
    assert len(c.knowledge) == 0
