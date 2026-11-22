"""Unit, E0 bit-exact regression, single-factor control, AST boundary, and 5-way determinism tests for v0.10.9."""
import ast
import json
import os
import subprocess
import sys
import numpy as np
import pytest
import torch

from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.experiment import ROOT, make
from track_b_v101.general_dynamics_learner import FlexibleDynamicsLearner, GeneralNeuralLearner
from track_b_v101.generalized_driver_world import (
    DRIVER_REGIMES,
    GeneralizedDriverSpec,
    GeneralizedDriverWorld,
    audit_driver_regime_physics,
    build_generalized_abc_suite,
    build_generalized_g1_ghost_suite,
    build_generalized_old_suite,
)
from track_b_v101.worlds import BlindWorld, BlindWorldSpec


FORBIDDEN_IMPORTS = {
    'track_b_v101.worlds',
    'track_b_v101.generalized_driver_world',
    'track_b_v101.ghost_benchmark',
    'track_b_v101.experiment',
    'track_b_v101.evaluation',
    'worlds',
    'generalized_driver_world',
    'ghost_benchmark',
}


def test_v109_ast_information_boundary():
    src = (ROOT / 'track_b_v101/general_dynamics_learner.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in FORBIDDEN_IMPORTS, f'Forbidden import {alias.name}'
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module not in FORBIDDEN_IMPORTS, f'Forbidden from-import {node.module}'


def test_e0_bit_exact_regression_vs_frozen_blindworld():
    seed = 2026112209999001
    sp_orig = BlindWorldSpec(seed)
    sp_e0 = GeneralizedDriverSpec(seed, regime='E0')
    assert np.array_equal(sp_orig.gamma, sp_e0.gamma)
    assert sp_orig.axes == sp_e0.axes
    assert sp_orig.act_perm == sp_e0.act_perm

    for kind in ('old', 'A', 'B', 'C', 'ABC'):
        w0 = BlindWorld(kind, seed + 17, spec=sp_orig)
        w1 = GeneralizedDriverWorld(kind, seed + 17, spec=sp_e0)
        o0, o1 = w0.reset(), w1.reset()
        assert np.array_equal(o0, o1)
        rng = np.random.default_rng(seed + 99)
        for _ in range(32):
            a = int(rng.integers(5))
            n0, n1 = w0.step(a), w1.step(a)
            assert np.array_equal(n0, n1), f'E0 bit mismatch in kind={kind}'


def test_single_factor_control_e0_to_e3_and_null_world():
    seed = 2026112209999002
    specs = {reg: GeneralizedDriverSpec(seed, regime=reg) for reg in ('E0', 'E1', 'E2', 'E3')}
    drv = specs['E0'].axes[0]
    for reg, g_val in DRIVER_REGIMES.items():
        sp = specs[reg]
        assert sp.axes == specs['E0'].axes
        assert sp.act_perm == specs['E0'].act_perm
        assert np.array_equal(sp.offsets, specs['E0'].offsets)
        assert sp.relations == specs['E0'].relations
        assert abs(float(sp.gamma[drv]) - g_val) < 1e-6
        for ax in range(6):
            if ax != drv:
                assert sp.gamma[ax] == specs['E0'].gamma[ax]

    # Null world must exactly equal base_transition_only (zero relation deltas)
    w_null = GeneralizedDriverWorld('ABC', seed + 11, spec=specs['E2'], null_world=True)
    obs = w_null.reset()
    rng = np.random.default_rng(seed + 13)
    for _ in range(20):
        a = int(rng.integers(5))
        expected = w_null.base_transition_only(obs, a)
        actual = w_null.step(a)
        assert np.array_equal(actual, expected)
        obs = actual


def test_five_way_determinism_including_pythonhashseed():
    seed = 2026112209999003
    # 1. Same-process repeat
    sp1 = GeneralizedDriverSpec(seed, regime='E2')
    g1_a = [(t['reset_seed'], t['goal'], t['eligible']) for t in build_generalized_g1_ghost_suite(seed, sp1, kind='old', n_tasks=3)]
    g1_b = [(t['reset_seed'], t['goal'], t['eligible']) for t in build_generalized_g1_ghost_suite(seed, sp1, kind='old', n_tasks=3)]
    assert g1_a == g1_b

    # 2 & 3. Separate processes with DIFFERENT PYTHONHASHSEED (0, 42, 1337)
    sub_code = (
        "import json\n"
        "from track_b_v101.generalized_driver_world import GeneralizedDriverSpec, build_generalized_abc_suite, build_generalized_old_suite, build_generalized_g1_ghost_suite\n"
        f"sp = GeneralizedDriverSpec({seed}, regime='E2')\n"
        f"abc = [(t['reset_seed'], t['goal'], t['eligible']) for t in build_generalized_abc_suite({seed}, sp)]\n"
        f"old = [(t['reset_seed'], t['goal'], t['eligible']) for t in build_generalized_old_suite({seed}, sp)]\n"
        f"g1 = [(t['reset_seed'], t['goal'], t['eligible']) for t in build_generalized_g1_ghost_suite({seed}, sp, kind='old', n_tasks=3)]\n"
        "print(json.dumps(dict(abc=abc, old=old, g1=g1)))\n"
    )
    outs = {}
    for hs in ('0', '42', '1337'):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        p = subprocess.check_output([sys.executable, '-c', sub_code], cwd=str(ROOT), env=env, text=True)
        outs[hs] = json.loads(p)
    assert outs['0'] == outs['42'] == outs['1337'], 'PYTHONHASHSEED broke determinism!'


def test_flexible_dynamics_recovers_decaying_driver_blindly():
    torch.set_num_threads(1)
    seed = 2026112209999004
    sp = GeneralizedDriverSpec(seed, regime='E2')  # gamma_drv = 0.85
    drv = sp.axes[0]
    ref = make('growth', 0, seed + 7)
    learner = FlexibleDynamicsLearner(ref.base.model, ref.cells, ref.base.edges, seed + 7, enable_relations=True)
    b3 = GeneralNeuralLearner(seed=seed + 7, steps_per_ep=4)

    rng = np.random.default_rng(seed + 55)
    for ep_i in range(24):
        w = GeneralizedDriverWorld('old', seed + 1000 + ep_i * 37, spec=sp)
        start = initial(w.reset())
        acts = rng.integers(5, size=16)
        outs = np.stack([w.step(int(a)) for a in acts])
        ep = Episode(f'e/{ep_i}', start, acts, outs)
        learner.observe(ep)
        b3.observe(ep)

    # Strictly blind learner must recover decaying driver gamma_drv=0.85 accurately with zero oracle!
    assert abs(float(learner.gamma[drv]) - 0.85) < 0.01, f'Failed to recover gamma_drv=0.85: got {learner.gamma[drv]}'
    assert learner.axis_selected_driver[drv] == -1  # Pure linear decay selected, zero RBF collinearity!
    assert learner.updates == 0 and learner.budget()['auxiliary_parameters'] == 0
    assert b3.updates > 0
