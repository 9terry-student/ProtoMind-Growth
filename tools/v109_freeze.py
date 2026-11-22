"""Phase 4-5: Power Analysis, Pre-Registered Protocol Freeze, and Fresh 63-Bit Seed Draw for Track B v0.10.9."""
import argparse
from datetime import datetime, timezone
import json
import secrets
import subprocess

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, file_hash
from track_b_v101.generalized_driver_world import DRIVER_REGIMES
from tools.v109_dev_study import all_prior_excluded_seeds_v109
from tools.v109_experiment import MAIN_MODELS, V109_CODE_FILES, V109_VERSION, v109_code_digest


def _git_head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip()


def write_freeze(n_worlds=48):
    excluded = all_prior_excluded_seeds_v109(include_dev=True)
    dev_path = ROOT / 'results/v109_development/v109_dev_study.json'
    dev_v2_path = ROOT / 'results/v109_development/v109_dev_v2_check.json'

    freeze = dict(
        version=V109_VERSION,
        utc=datetime.now(timezone.utc).isoformat(),
        git_commit_pre_freeze=_git_head(),
        v109_code_sha256=v109_code_digest(),
        v101_code_sha256=code_digest(),
        files={rel: file_hash(ROOT / rel) for rel in V109_CODE_FILES},
        dev_study_sha256=file_hash(dev_path) if dev_path.exists() else None,
        dev_v2_sha256=file_hash(dev_v2_path) if dev_v2_path.exists() else None,
        design=dict(
            independent_unit='environment_seed',
            n_confirmation_worlds=int(n_worlds),
            expansion_rule='If E0 eligible ABC worlds < 24 OR E2 eligible ABC worlds < 18 at N=48, expand once to N=64 using fresh disjoint seeds.',
            driver_regimes=DRIVER_REGIMES,
            single_factor_control='ONLY gamma[drv] changes across E0(1.00), E1(0.97), E2(0.85), E3(0.70); all other world parameters identical per seed.',
            models=list(MAIN_MODELS) + ['B2_relations_only (E0, E2)'],
            schedule_144_eps='old(16)->A(32)->B(32)->C(32)->ABC(16)->old(16) on identical paired experience stream per (seed, regime)',
            null_world_fpr_regimes=['E0', 'E2', 'E3'],
            generalization_evals=['Within-Family (E0..E3)', 'OOD Zero-Adaptation (E0->E1..E3)', 'Budgeted Adaptation (E0->E2 16 eps)', 'Old-Family Return (E0->E2->E0)'],
            retention_metric='Exact 4-way decomposition (exact_set_retention, dropped, newly_discovered, spec_change_rate)',
            determinism_contract='Zero Python builtin hash(str) in benchmark generators; verified across PYTHONHASHSEED=0,42,1337.',
        ),
        power_analysis=dict(
            basis='v109_dev_study (N=8) + v109_dev_v2_check (N=4)',
            c1_base_dynamics=dict(n_worlds=n_worlds, expected_power='>0.99 for B1 vs B3 neural (d>1.5) and B1 vs B0 on E0'),
            c2_discovery_and_null_fpr=dict(n_worlds=n_worlds, null_candidate_slots=n_worlds * 20, expected_power='>0.999 for B2 vs B2_rel_only FAR'),
            c3_c5_compositional=dict(expected_elig_worlds=dict(E0='~30', E1='~30', E2='~24', E3='~12'), expected_power='>0.99 for B2 vs B1 (0%) and remove/shuffle (0%)'),
            h5_e0_non_inferiority=dict(ni_margins=dict(r128=-0.05, post_abc=-0.05, old_plan=-0.05, abc_mse_upper=0.0010), expected_power='>0.95 (one-sided alpha=0.025)'),
        ),
        preregistered_hypotheses=dict(
            H1_structural_dependency='Evaluate whether B0 degrades from E0 to E1..E3 on R@128, abc_mse, and physical ABC eligibility (Holm p_holm < 0.05; honestly report FALSIFIED/PARTIAL if B0 rel_gains fallback survives scalar decay).',
            H2_base_dynamics_generalization='B1 (no invariant-driver assumption) reduces base-dynamics MSE vs B0 across E0..E3 and outperforms general neural B3 on E2/E3 (Holm p_holm < 0.05).',
            H3_relation_discovery_restoration='B2 significantly reduces ABC MSE vs dynamics-only B1 across E1..E3 and reduces FAR vs relations-only B2_relations_only while controlling Null FPR (Holm p_holm < 0.05).',
            H4_compositional_restoration='B2 achieves significantly higher Post-ABC compositional success than B1 (0%) and B3 neural across E1..E3, and drops to 0% under causal remove/shuffle (Holm p_holm < 0.05).',
            H5_e0_preservation_ni='B2 preserves B0 performance on original E0 within pre-registered NI margins (R@128 >= -0.05, Post ABC >= -0.05, OLD >= -0.05, ABC MSE <= +0.0010; one-sided ni_p < 0.025).',
            H6_resource_efficiency='Full cost transparency: CPU, parameters, LUT scalars, peak RSS, 0 aux SGD, 0 self-transitions across B0..B4.',
        ),
        n_excluded_prior_seeds=len(excluded),
        excluded_prior_seeds=excluded,
    )
    out = ROOT / 'docs/v109_confirmation_freeze.json'
    write_json(out, freeze)
    print(f"Wrote freeze {out} (freeze_sha256={file_hash(out)}, v109_code_sha256={freeze['v109_code_sha256']}, excluded={len(excluded)})")


def draw_seeds(n_worlds=48):
    freeze_path = ROOT / 'docs/v109_confirmation_freeze.json'
    freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
    assert freeze['v109_code_sha256'] == v109_code_digest(), 'Code changed since freeze!'
    excluded = set(int(x) for x in freeze['excluded_prior_seeds'])
    drawn = []
    drawn_set = set()
    while len(drawn) < n_worlds:
        cand = secrets.randbits(63)
        if cand < 10**12 or cand in excluded or cand in drawn_set:
            continue
        drawn.append(int(cand))
        drawn_set.add(int(cand))
    payload = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        frozen_commit=_git_head(),
        freeze_sha256=file_hash(freeze_path),
        frozen_v109_code_sha256=freeze['v109_code_sha256'],
        method=f'secrets.randbits(63), lower bound 10^12, strictly disjoint from all {len(excluded)} prior seeds, zero inspection or replacement',
        total_seeds=len(drawn),
        seeds=drawn,
    )
    out = ROOT / 'docs/v109_confirmation_seeds.json'
    write_json(out, payload)
    print(f"Drew {len(drawn)} fresh 63-bit confirmation seeds -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=('freeze', 'draw'))
    ap.add_argument('--n', type=int, default=48)
    args = ap.parse_args()
    if args.action == 'freeze':
        write_freeze(n_worlds=args.n)
    else:
        draw_seeds(n_worlds=args.n)


if __name__ == '__main__':
    main()
