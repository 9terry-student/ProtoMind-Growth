"""Phase A1: Causal ablation of auxiliary sgd_head (S0 vs S1 vs S2) + Fair Neural Attribution.

Compares S0 (Frozen Growth with dead sgd_head), S1 (NoAuxSGDLearner), and
S2 (FunctionalResidualSGDLearner) on identical experience streams across 12 seeds,
checking ALL 12 required quantities:
1. Prediction output (max abs diff & bit-exact equality)
2. Relation discovery step
3. Relation approvals & retractions (events)
4. Relation parameters (net.blocks, discovered_specs, gamma, driver_axis, node_lut)
5. Zero-shot planning actions
6. Actual goal success rates (ZS ABC@112, Post ABC@128, OLD@128, OLD@144)
7. Checkpoint SHA-256
8. CPU time (train_seconds, total_cpu)
9. Training updates & train_rows
10. Effective inference parameters vs auxiliary parameters
11. Peak RSS memory (64-bit Windows)
12. Replay & hold evaluation costs

Also runs a controlled Fair Neural Mechanism Attribution benchmark on 6 seeds
using identical experience streams (same observations/actions/initial states,
matched compute budget, and analytic-feature neural control).
"""
import json
import os
from pathlib import Path
from time import process_time
import numpy as np
import torch
from torch import nn

from track_b_origin.persistence import write_json
from track_b_v05.core import features
from track_b_v101.contextual_gate import BlindContextualGate
from track_b_v101.exec_feedback_planner import execute_with_feedback_planner
from track_b_v101.experiment import make, suite
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.no_aux_sgd import NoAuxSGDLearner, FunctionalResidualSGDLearner
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v106_dev_studies import eval_regime_prediction, build_old_revisit_suite
from tools.v107_dev_suite import collect_step_by_step_ext
from tools.v107_experiment import _peak_rss_mb_64


PHASE_A_SEEDS = [2026112208000001 + i for i in range(12)]
PHASE_A_SCHEDULE = (
    ('old', 16), ('A', 32), ('B', 32), ('C', 32),
    ('ABC', 16), ('old', 16),
)  # 144 episodes = 2,304 transitions


def _collect_fixed_stream(seed, body_idx, spec):
    """Collect a deterministic 144-episode stream using frozen S0 explorer so S0/S1/S2 see IDENTICAL data."""
    base_learner = make('growth', body_idx, seed + 7)
    explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
    gate = BlindContextualGate(
        mode='blind_recent_fit', recent_n=4, decay=0.40,
        act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
    )
    episodes = []
    ep_idx = 0
    for kind, count in PHASE_A_SCHEDULE:
        for _ in range(count):
            ep, _, _ = collect_step_by_step_ext(kind, seed + ep_idx * 997, ep_idx, spec, base_learner, explorer, length=16)
            base_learner.observe(ep)
            gate.update(base_learner, ep_num=ep_idx + 1)
            episodes.append((kind, ep))
            ep_idx += 1
    return episodes


def _make_learner_variant(variant, body_idx, seed):
    if variant == 'S0_frozen_growth':
        return make('growth', body_idx, seed + 7)
    # Reuse make() to get exact frozen v09 checkpoint (model, cells, edges)
    ref = make('growth', body_idx, seed + 7)
    model = ref.base.model
    cells = ref.cells
    edges = ref.base.edges
    if variant == 'S1_no_aux_sgd':
        return NoAuxSGDLearner(model, cells, edges, seed + 7)
    if variant == 'S2_functional_residual_sgd':
        return FunctionalResidualSGDLearner(model, cells, edges, seed + 7)
    raise ValueError(variant)


def _eval_plan_suite(learner, sp, tasks, world_kind, mode='C0_always_on'):
    results = []
    for t in tasks:
        if not t.get('eligible', True):
            continue
        env = BlindWorld(world_kind, t['reset_seed'], sp, disable=t.get('disabled', ()))
        env.reset()
        env.obs = np.array(t['start'][:6], dtype=np.float32, copy=True)
        res = execute_with_feedback_planner(
            learner, env, t['start'], t['horizon'], t['axis'], t['goal'],
            tolerance=t['tolerance'], mode=mode,
        )
        results.append(dict(
            tag=t.get('tag', world_kind),
            success=bool(res['success']),
            error=float(res['error']),
            actions=list(res['actions']),
        ))
    return results


def _run_variant_on_stream(variant, body_idx, seed, spec, episodes, abc_tasks, old_tasks):
    torch.set_num_threads(1)
    learner = _make_learner_variant(variant, body_idx, seed)
    gate = BlindContextualGate(
        mode='blind_recent_fit', recent_n=4, decay=0.40,
        act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
    )
    t0 = process_time()
    online_preds = []
    zs_abc_112 = None
    post_abc_128 = None
    old_128 = None
    old_144 = None
    mse_abc_128 = None
    mse_old_144 = None
    ckpt_112 = None
    ckpt_144 = None

    for idx, (kind, ep) in enumerate(episodes):
        x = ep.histories()
        a = ep.actions
        _, _, target = learner.base.nodes(x, a)
        source = np.roll(target, 1)
        source[0] = -1
        p_before, _ = learner.predict(x, a, source, planning=False)
        online_preds.append(p_before.astype(np.float32))
        learner.observe(ep)
        gate.update(learner, ep_num=idx + 1)

        ep_num = idx + 1
        if ep_num == 112:
            learner.snapshot(112)
            ckpt_112 = learner.knowledge[-1]['metadata']['sha256']
            zs_abc_112 = _eval_plan_suite(learner, spec, abc_tasks, 'ABC', mode='C0_always_on')
        elif ep_num == 128:
            mse_abc_128 = float(eval_regime_prediction(learner, seed, spec, 'ABC'))
            post_abc_128 = _eval_plan_suite(learner, spec, abc_tasks, 'ABC', mode='C0_always_on')
            old_128 = _eval_plan_suite(learner, spec, old_tasks, 'old', mode='C0_always_on')
        elif ep_num == 144:
            learner.snapshot(144)
            ckpt_144 = learner.knowledge[-1]['metadata']['sha256']
            mse_old_144 = float(eval_regime_prediction(learner, seed, spec, 'old'))
            old_144 = _eval_plan_suite(learner, spec, old_tasks, 'old', mode='C0_always_on')

    total_cpu = float(process_time() - t0)
    b = learner.budget()
    blocks_np = {k: v.detach().numpy().copy() for k, v in learner.net.blocks.items()}
    return dict(
        variant=variant,
        seed=seed,
        online_preds=np.concatenate(online_preds, axis=0),
        discovered={int(k): int(v) for k, v in learner.discovered.items()},
        discovered_specs={int(k): dict(v) for k, v in learner.discovered_specs.items()},
        n_events=len(learner.events),
        n_approved_events=sum(1 for e in learner.events if e.get('approved')),
        events_sig=[(int(e['at']), int(e['slot']), bool(e['approved'])) for e in learner.events],
        blocks_np=blocks_np,
        gamma=learner.gamma.copy(),
        driver_axis=learner.driver_axis.copy(),
        node_lut=learner.node_lut.copy(),
        ckpt_112=ckpt_112,
        ckpt_144=ckpt_144,
        zs_abc_112=zs_abc_112,
        post_abc_128=post_abc_128,
        old_128=old_128,
        old_144=old_144,
        mse_abc_128=mse_abc_128,
        mse_old_144=mse_old_144,
        total_cpu=total_cpu,
        train_seconds=float(b['train_seconds']),
        updates=int(b['updates']),
        train_rows=int(b['train_rows']),
        parameters=int(b['parameters']),
        auxiliary_parameters=int(b['auxiliary_parameters']),
        node_lut_scalars=int(b['node_lut_scalars']),
        replay_rows=int(b['replay_rows']),
        reserved_hold_rows=int(b['reserved_hold_rows']),
        node_fit_rows=int(b['node_fit_rows']),
        relation_fit_rows=int(b['relation_fit_rows']),
        gate_rows=int(b['gate_rows']),
        peak_rss_mb=_peak_rss_mb_64(),
    )


class _FairAnalyticFeatureMLP(nn.Module):
    """MLP given identical observation/action history + generic multi-axis RBF & slot-route features,
    WITHOUT hardcoding invariant driver axis or 1D hinge relation form.
    """
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z)


def _build_generic_features(x, a, route, include_rbf=False):
    parts = [x[:, :6], np.eye(5, dtype=np.float32)[a], route]
    if include_rbf:
        centers = np.linspace(-0.85, 0.85, 9, dtype=np.float32)[None, None, :]
        rbf = np.exp(-0.5 * ((x[:, :6, None] - centers) / 0.22) ** 2).reshape(len(x), -1)
        parts.append(rbf.astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def _run_fair_neural_control(mode, body_idx, seed, spec, episodes):
    """Train fair compute-matched neural baselines on the EXACT same 144-episode stream."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = process_time()
    include_rbf = (mode == 'N2_neural_analytic_features')
    in_dim = (6 + 5 + 30 + (54 if include_rbf else 0)) if mode != 'N0_neural_standard' else None

    if mode == 'N0_neural_standard':
        learner = make('neural', body_idx, seed + 7)
        mse_abc_128 = None
        mse_old_144 = None
        for idx, (_, ep) in enumerate(episodes):
            learner.observe(ep)
            if idx + 1 == 128:
                mse_abc_128 = float(eval_regime_prediction(learner, seed, spec, 'ABC'))
            elif idx + 1 == 144:
                mse_old_144 = float(eval_regime_prediction(learner, seed, spec, 'old'))
        b = learner.budget()
        return dict(
            mode=mode, seed=seed,
            parameters=int(b['parameters']),
            updates=int(b['updates']),
            train_rows=int(b['train_rows']),
            cpu_seconds=float(process_time() - t0),
            mse_abc_128=mse_abc_128,
            mse_old_144=mse_old_144,
        )

    net = _FairAnalyticFeatureMLP(in_dim, hidden=128)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
    fit_x, fit_y = [], []
    updates = 0
    train_rows = 0
    mse_abc_128 = None
    mse_old_144 = None

    def _eval_mlp(kind, eval_seed):
        errs = []
        for i in range(8):
            env = BlindWorld(kind, eval_seed + i * 31, spec=spec)
            obs = env.reset()
            prev = -1
            erng = np.random.default_rng(eval_seed + i * 97)
            for _ in range(16):
                a = int(erng.integers(5))
                route = np.zeros((1, 30), dtype=np.float32)
                route[0, a] = 1.0
                if prev >= 0:
                    route[0, 5 + 5 * prev + a] = 1.0
                feat = _build_generic_features(obs[None, :], np.array([a]), route, include_rbf=include_rbf)
                with torch.no_grad():
                    pred = net(torch.as_tensor(feat)).numpy()[0]
                actual = env.step(a)
                errs.append(float(np.mean((pred - actual) ** 2)))
                obs = actual
                prev = a
        return float(np.mean(errs))

    for idx, (_, ep) in enumerate(episodes):
        x = ep.histories()
        a = ep.actions
        y = ep.outcomes
        prior = np.where(np.sum(x[:, 18:23], axis=1) > 0, np.argmax(x[:, 18:23], axis=1), -1)
        route = np.zeros((len(a), 30), dtype=np.float32)
        route[np.arange(len(a)), a] = 1.0
        valid = prior >= 0
        route[np.flatnonzero(valid), 5 + 5 * prior[valid] + a[valid]] = 1.0
        if (idx + 1) % 4 != 0:  # Same 3:1 fit/hold boundary!
            fit_x.append(_build_generic_features(x, a, route, include_rbf=include_rbf))
            fit_y.append(y.astype(np.float32))
        if fit_x:
            X_all = np.concatenate(fit_x, axis=0)
            Y_all = np.concatenate(fit_y, axis=0)
            X_rec = np.concatenate(fit_x[-6:], axis=0)
            Y_rec = np.concatenate(fit_y[-6:], axis=0)
            # 24 steps x 64 rows/ep => matched CPU ~8-12s/run
            for _ in range(24):
                i_r = rng.integers(len(X_rec), size=32)
                i_p = rng.integers(len(X_all), size=32)
                bx = np.concatenate([X_rec[i_r], X_all[i_p]], axis=0)
                by = np.concatenate([Y_rec[i_r], Y_all[i_p]], axis=0)
                pred = net(torch.as_tensor(bx))
                loss = (pred - torch.as_tensor(by)).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
                updates += 1
                train_rows += 64
        if idx + 1 == 128:
            mse_abc_128 = _eval_mlp('ABC', seed + 50001)
        elif idx + 1 == 144:
            mse_old_144 = _eval_mlp('old', seed + 60001)

    return dict(
        mode=mode, seed=seed,
        parameters=int(sum(p.numel() for p in net.parameters())),
        updates=int(updates),
        train_rows=int(train_rows),
        cpu_seconds=float(process_time() - t0),
        mse_abc_128=mse_abc_128,
        mse_old_144=mse_old_144,
    )


def main():
    out_dir = Path('results/v108_phase_a')
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed = []
    neural_attr = []

    for s_idx, seed in enumerate(PHASE_A_SEEDS):
        body_idx = s_idx % 5
        spec = BlindWorldSpec(seed)
        episodes = _collect_fixed_stream(seed, body_idx, spec)
        abc_tasks = suite(seed)
        old_tasks = build_old_revisit_suite(seed, spec)

        r0 = _run_variant_on_stream('S0_frozen_growth', body_idx, seed, spec, episodes, abc_tasks, old_tasks)
        r1 = _run_variant_on_stream('S1_no_aux_sgd', body_idx, seed, spec, episodes, abc_tasks, old_tasks)
        r2 = _run_variant_on_stream('S2_functional_residual_sgd', body_idx, seed, spec, episodes, abc_tasks, old_tasks)

        # Bit-exact S0 vs S1 equivalence checks
        max_pred_diff = float(np.max(np.abs(r0['online_preds'] - r1['online_preds'])))
        pred_bit_exact = bool(np.array_equal(r0['online_preds'], r1['online_preds']))
        discovered_exact = bool(r0['discovered'] == r1['discovered'])
        events_exact = bool(r0['events_sig'] == r1['events_sig'])
        blocks_exact = bool(
            set(r0['blocks_np'].keys()) == set(r1['blocks_np'].keys())
            and all(np.array_equal(r0['blocks_np'][k], r1['blocks_np'][k]) for k in r0['blocks_np'])
        )
        gamma_exact = bool(np.array_equal(r0['gamma'], r1['gamma']))
        driver_exact = bool(np.array_equal(r0['driver_axis'], r1['driver_axis']))
        lut_exact = bool(np.array_equal(r0['node_lut'], r1['node_lut']))
        ckpt_112_exact = bool(r0['ckpt_112'] == r1['ckpt_112'])
        ckpt_144_exact = bool(r0['ckpt_144'] == r1['ckpt_144'])
        zs_actions_exact = bool(
            [x['actions'] for x in r0['zs_abc_112']] == [x['actions'] for x in r1['zs_abc_112']]
        )
        post_actions_exact = bool(
            [x['actions'] for x in r0['post_abc_128']] == [x['actions'] for x in r1['post_abc_128']]
        )
        old_actions_exact = bool(
            [x['actions'] for x in r0['old_144']] == [x['actions'] for x in r1['old_144']]
        )

        def _rate(lst):
            return float(np.mean([x['success'] for x in lst])) if lst else None

        rec = dict(
            seed=seed,
            s0_vs_s1=dict(
                max_pred_diff=max_pred_diff,
                pred_bit_exact=pred_bit_exact,
                discovered_exact=discovered_exact,
                events_exact=events_exact,
                blocks_exact=blocks_exact,
                gamma_exact=gamma_exact,
                driver_exact=driver_exact,
                lut_exact=lut_exact,
                ckpt_112_exact=ckpt_112_exact,
                ckpt_144_exact=ckpt_144_exact,
                zs_actions_exact=zs_actions_exact,
                post_actions_exact=post_actions_exact,
                old_actions_exact=old_actions_exact,
                all_bit_exact=bool(
                    pred_bit_exact and discovered_exact and events_exact and blocks_exact
                    and gamma_exact and driver_exact and lut_exact and ckpt_112_exact
                    and ckpt_144_exact and zs_actions_exact and post_actions_exact and old_actions_exact
                ),
            ),
            variants={
                v['variant']: dict(
                    n_discovered=len(v['discovered']),
                    n_events=v['n_events'],
                    n_approved_events=v['n_approved_events'],
                    mse_abc_128=round(v['mse_abc_128'], 6),
                    mse_old_144=round(v['mse_old_144'], 6),
                    zs_abc_112_rate=_rate(v['zs_abc_112']),
                    post_abc_128_rate=_rate(v['post_abc_128']),
                    old_128_rate=_rate(v['old_128']),
                    old_144_rate=_rate(v['old_144']),
                    total_cpu=round(v['total_cpu'], 4),
                    train_seconds=round(v['train_seconds'], 4),
                    updates=v['updates'],
                    train_rows=v['train_rows'],
                    parameters=v['parameters'],
                    auxiliary_parameters=v['auxiliary_parameters'],
                    node_lut_scalars=v['node_lut_scalars'],
                    replay_rows=v['replay_rows'],
                    reserved_hold_rows=v['reserved_hold_rows'],
                    node_fit_rows=v['node_fit_rows'],
                    relation_fit_rows=v['relation_fit_rows'],
                    gate_rows=v['gate_rows'],
                    peak_rss_mb=round(v['peak_rss_mb'], 2),
                    ckpt_144=v['ckpt_144'],
                )
                for v in (r0, r1, r2)
            },
        )
        per_seed.append(rec)
        print(
            f"[Phase A {s_idx+1:2d}/12] seed={seed} bit_exact={rec['s0_vs_s1']['all_bit_exact']} "
            f"cpu(S0={r0['total_cpu']:.2f}s S1={r1['total_cpu']:.2f}s S2={r2['total_cpu']:.2f}s) "
            f"ABC128(S0={r0['mse_abc_128']:.5f} S2={r2['mse_abc_128']:.5f}) "
            f"old144(S0={r0['mse_old_144']:.5f} S2={r2['mse_old_144']:.5f})",
            flush=True,
        )

        if s_idx < 6:
            na = dict(seed=seed, S1_mse_abc_128=round(r1['mse_abc_128'], 6), S1_mse_old_144=round(r1['mse_old_144'], 6), S1_cpu=round(r1['total_cpu'], 3))
            for nmode in ('N0_neural_standard', 'N1_neural_matched_compute', 'N2_neural_analytic_features'):
                nr = _run_fair_neural_control(nmode, body_idx, seed, spec, episodes)
                na[nmode] = nr
            neural_attr.append(na)
            print(
                f"   [Neural Attr {s_idx+1}/6] S1={r1['mse_abc_128']:.5f} "
                f"N0={na['N0_neural_standard']['mse_abc_128']:.5f} "
                f"N1={na['N1_neural_matched_compute']['mse_abc_128']:.5f} "
                f"N2={na['N2_neural_analytic_features']['mse_abc_128']:.5f}",
                flush=True,
            )

    def _avg(lst):
        xs = [x for x in lst if x is not None]
        return round(float(np.mean(xs)), 6) if xs else None

    summary = dict(
        n_seeds=len(per_seed),
        s0_vs_s1_all_bit_exact_count=sum(1 for r in per_seed if r['s0_vs_s1']['all_bit_exact']),
        s0_vs_s1_max_pred_diff=float(max(r['s0_vs_s1']['max_pred_diff'] for r in per_seed)),
        variants={
            vname: dict(
                mean_total_cpu=_avg([r['variants'][vname]['total_cpu'] for r in per_seed]),
                mean_train_seconds=_avg([r['variants'][vname]['train_seconds'] for r in per_seed]),
                mean_updates=_avg([r['variants'][vname]['updates'] for r in per_seed]),
                mean_train_rows=_avg([r['variants'][vname]['train_rows'] for r in per_seed]),
                mean_parameters=_avg([r['variants'][vname]['parameters'] for r in per_seed]),
                mean_auxiliary_parameters=_avg([r['variants'][vname]['auxiliary_parameters'] for r in per_seed]),
                mean_mse_abc_128=_avg([r['variants'][vname]['mse_abc_128'] for r in per_seed]),
                mean_mse_old_144=_avg([r['variants'][vname]['mse_old_144'] for r in per_seed]),
                mean_zs_abc_112_rate=_avg([r['variants'][vname]['zs_abc_112_rate'] for r in per_seed]),
                mean_post_abc_128_rate=_avg([r['variants'][vname]['post_abc_128_rate'] for r in per_seed]),
                mean_old_144_rate=_avg([r['variants'][vname]['old_144_rate'] for r in per_seed]),
                mean_peak_rss_mb=_avg([r['variants'][vname]['peak_rss_mb'] for r in per_seed]),
            )
            for vname in ('S0_frozen_growth', 'S1_no_aux_sgd', 'S2_functional_residual_sgd')
        },
        neural_attribution_summary=dict(
            n_seeds=len(neural_attr),
            S1_abc128=_avg([x['S1_mse_abc_128'] for x in neural_attr]),
            S1_old144=_avg([x['S1_mse_old_144'] for x in neural_attr]),
            S1_cpu=_avg([x['S1_cpu'] for x in neural_attr]),
            N0_abc128=_avg([x['N0_neural_standard']['mse_abc_128'] for x in neural_attr]),
            N0_old144=_avg([x['N0_neural_standard']['mse_old_144'] for x in neural_attr]),
            N0_cpu=_avg([x['N0_neural_standard']['cpu_seconds'] for x in neural_attr]),
            N1_abc128=_avg([x['N1_neural_matched_compute']['mse_abc_128'] for x in neural_attr]),
            N1_old144=_avg([x['N1_neural_matched_compute']['mse_old_144'] for x in neural_attr]),
            N1_cpu=_avg([x['N1_neural_matched_compute']['cpu_seconds'] for x in neural_attr]),
            N2_abc128=_avg([x['N2_neural_analytic_features']['mse_abc_128'] for x in neural_attr]),
            N2_old144=_avg([x['N2_neural_analytic_features']['mse_old_144'] for x in neural_attr]),
            N2_cpu=_avg([x['N2_neural_analytic_features']['cpu_seconds'] for x in neural_attr]),
        ),
        per_seed=per_seed,
        neural_attribution=neural_attr,
    )
    s0_tr = summary['variants']['S0_frozen_growth']['mean_train_seconds']
    s1_tr = summary['variants']['S1_no_aux_sgd']['mean_train_seconds']
    summary['s1_train_cpu_saving_pct'] = round(100.0 * (s0_tr - s1_tr) / max(s0_tr, 1e-9), 2)
    s0_tot = summary['variants']['S0_frozen_growth']['mean_total_cpu']
    s1_tot = summary['variants']['S1_no_aux_sgd']['mean_total_cpu']
    summary['s1_total_cpu_saving_pct'] = round(100.0 * (s0_tot - s1_tot) / max(s0_tot, 1e-9), 2)

    out_path = out_dir / 'sgd_head_causal_ablation.json'
    write_json(out_path, summary)
    print(f"\nSaved {out_path}")
    print(json.dumps({k: v for k, v in summary.items() if k not in ('per_seed', 'neural_attribution')}, indent=2))


if __name__ == '__main__':
    main()
