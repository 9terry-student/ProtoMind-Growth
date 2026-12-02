"""DC-JEPA v2: untrained audit and separately locked G-MIXDOG-07 stages."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil, cos, isfinite, log, pi, sqrt
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
from time import process_time

import numpy as np
from scipy.stats import t
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch
from mixdog_phase1_single_tool.eval import metrics
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import build_world_bundle as sanity_world
from mixdog_phase1_single_tool_003.core.dc_jepa import DCJEPA, MIN_GAIN, conv_pool
from mixdog_phase1_single_tool_003.core.dc_jepa import dc_jepa_loss, standardize
from mixdog_phase1_single_tool_003.core.lc2 import LC2Config, _initial_chart, fit_trajectory_model
from mixdog_phase1_single_tool_003.eval import n03_retina_worlds as retina
from mixdog_phase1_single_tool_003.eval.opportunity_worlds import _rng
from mixdog_phase1_single_tool_003.experiments.n01_measurement_opportunity import (
    DEFAULT_B2, episode_splits, observable_scores,
)


PATH_ID = "G-MIXDOG-07"
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REGISTRATION = Path(__file__).resolve().parents[1] / "records" / "GRADIENT_REGISTRATION.json"
ROOTS = tuple(range(2302100, 2302112))
A1_ROOTS = ROOTS[:6]
A2_ROOTS = tuple(range(2302106, 2302118))
A3_SANITY_ROOTS = ROOTS[6:8]
A3_DIAGNOSTIC_ROOTS = ROOTS[6:10]
CONFIRMATION_ROOTS = tuple(range(2302001, 2302025))
TRAINED = ("trained_scalar", "trained_pool_B2")
CONTROLS = ("untrained_pool_B2", "rc128_B2")
STEPS = 400
CHECK_INTERVAL = 25
HALT_SD = 0.35
SESOI = log(0.80)
BOOTSTRAP_SEED = 2302198
BOOTSTRAP_REPLICATES = 9999
RC128_CONV_SEED = 2309901
SUPPORTED = "SUPPORTED"
EXCLUDED = "PRACTICAL_BENEFIT_EXCLUDED"
INCONCLUSIVE = "INCONCLUSIVE"
TRAJ_CONFIG = LC2Config()
B2_GATE = DEFAULT_B2()
CERT_THRESHOLDS = (B2_GATE.cert_thresh_act, B2_GATE.cert_thresh_state, B2_GATE.cert_thresh_comp2)
COUNTS = {"backward_passes": 0, "optimizer_steps": 0}
SOURCE_FILES = (
    "mixdog_phase1_single_tool_003/core/dc_jepa.py",
    "mixdog_phase1_single_tool_003/experiments/run_dcjepa.py",
    "mixdog_phase1_single_tool_003/core/lc2.py",
    "mixdog_phase1_single_tool_003/eval/n03_retina_worlds.py",
    "mixdog_phase1_single_tool_003/eval/opportunity_worlds.py",
    "mixdog_phase1_single_tool_003/experiments/n01_measurement_opportunity.py",
    "mixdog_phase1_single_tool_002/eval/p1st002_worlds.py",
    "mixdog_phase1_single_tool/core/co_jepa_acor.py",
    "mixdog_phase1_single_tool/core/types.py",
    "mixdog_phase1_single_tool/eval/scalar_worlds.py",
    "mixdog_phase1_single_tool/eval/metrics.py",
)
DECISION_PROTOCOL = {
    "rule": "A",
    "sesoi_log_ratio": SESOI,
    "confidence": 0.95,
    "required_agreement": ["paired_t", "studentized_paired_bootstrap"],
    "bootstrap_seed": BOOTSTRAP_SEED,
    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    "D_cert_B2_gate": "report_only",
    "intersection_union_exclusion_type_I_error_upper_bound": 0.05,
    "missing_primary_seed_rule": "H-N2 can be SUPPORTED only if all 24 seeds have the primary-arm metric; otherwise EXCLUDED or INCONCLUSIVE on available seeds.",
}


def approval_hash(spec):
    return sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def run_marker_path(phase, spec_hash, results_dir=None):
    base = RESULTS_DIR if results_dir is None else results_dir
    return base / f"g07_phase_{phase.lower()}_{spec_hash[:16]}.run_marker.json"


def require_approval(phase, registration=None):
    try:
        path = REGISTRATION if registration is None else registration
        spec = json.loads(path.read_text(encoding="utf-8"))["paths"][PATH_ID]["phases"][phase]
        budget = spec["approved_budget_cpu_h"]
        if (spec["status"] == "APPROVED" and type(budget) in (int, float)
                and isfinite(budget) and budget > 0):
            return spec
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise PermissionError(f"{PATH_ID}: {phase} requires separate approval and a positive CPU budget")


def check_run_marker(phase, spec, results_dir=None):
    spec_hash = approval_hash(spec)
    marker = run_marker_path(phase, spec_hash, results_dir)
    if marker.exists():
        raise PermissionError(f"{PATH_ID}: {phase} approval has already been used ({marker.name}); a rerun needs a new approval")
    return marker, spec_hash


def claim_run_marker(marker, phase, spec_hash):
    payload = {
        "path_id": PATH_ID,
        "phase": phase,
        "approval_sha256": spec_hash,
        "claimed_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with marker.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    except FileExistsError as exc:
        raise PermissionError(f"{PATH_ID}: {phase} approval has already been used ({marker.name}); a rerun needs a new approval") from exc


def provenance_metadata():
    head = None
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        head = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    hashes = {}
    for rel in SOURCE_FILES:
        path = REPO_ROOT / rel
        if path.is_file():
            hashes[rel] = sha256(path.read_bytes()).hexdigest()
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": head,
        "source_sha256": hashes,
    }


def three_way_decision(lo, hi):
    if not (isfinite(lo) and isfinite(hi) and lo <= hi):
        raise ValueError("Expected a finite ordered confidence interval")
    if hi < SESOI:
        return SUPPORTED
    if lo > SESOI:
        return EXCLUDED
    return INCONCLUSIVE


def intersection_union(first, second):
    pair = (first, second)
    if not all(result in (SUPPORTED, EXCLUDED, INCONCLUSIVE) for result in pair):
        raise ValueError("Invalid component decision")
    if EXCLUDED in pair:
        return EXCLUDED
    return SUPPORTED if pair == (SUPPORTED, SUPPORTED) else INCONCLUSIVE


def studentized_bootstrap_ci(values, center, se):
    if se == 0:
        return None
    n = len(values)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.asarray(values)[rng.integers(n, size=(BOOTSTRAP_REPLICATES, n))]
    delta = draws.mean(axis=1) - center
    sd = draws.std(axis=1, ddof=1)
    flat = np.ptp(draws, axis=1) == 0
    delta[flat] = draws[flat, 0] - center
    if np.any(flat & (delta == 0)):
        return None
    pivot = np.where(delta < 0, -np.inf, np.inf)
    np.divide(delta * sqrt(n), sd, out=pivot, where=~flat)
    qlo, qhi = np.quantile(pivot, [0.025, 0.975], method="inverted_cdf")
    if not (isfinite(qlo) and isfinite(qhi)):
        return None
    return [float(center - qhi * se), float(center - qlo * se)]


def paired_contrast(rows, arm, control):
    values, available, missing = [], [], []
    for row in rows:
        scores = row["arms"]
        arm_entry = scores.get(arm)
        ctrl_entry = scores.get(control)
        if (not arm_entry or not ctrl_entry
                or arm_entry.get("log_1_minus_r2") is None
                or ctrl_entry.get("log_1_minus_r2") is None):
            values.append(None)
            missing.append(row["root"])
        else:
            diff = arm_entry["log_1_minus_r2"] - ctrl_entry["log_1_minus_r2"]
            values.append(diff)
            available.append(diff)
    center = mean(available) if available else None
    sd = t_ci = bootstrap_ci = None
    if len(available) >= 2:
        sd = stdev(available)
        se = sd / sqrt(len(available))
        half = float(t.ppf(0.975, len(available) - 1)) * se
        t_ci = [center - half, center + half]
        bootstrap_ci = studentized_bootstrap_ci(available, center, se)
    t_verdict = three_way_decision(*t_ci) if t_ci is not None else INCONCLUSIVE
    bootstrap_verdict = three_way_decision(*bootstrap_ci) if bootstrap_ci is not None else INCONCLUSIVE
    agreed = t_verdict if t_verdict == bootstrap_verdict else INCONCLUSIVE
    decision = INCONCLUSIVE if missing and agreed == SUPPORTED else agreed
    return {"paired_log_ratios": values, "n_available": len(available), "missing_seeds": missing,
            "mean": center, "sd_log": sd, "paired_t_ci95": t_ci, "bootstrap_t_ci95": bootstrap_ci,
            "paired_t_verdict": t_verdict, "bootstrap_t_verdict": bootstrap_verdict,
            "decision": decision}


def confirmation_decision(rows, primary, expected_roots=CONFIRMATION_ROOTS):
    by_root = {row["root"]: row for row in rows}
    missing_primary = [
        root for root in expected_roots
        if root not in by_root or by_root[root]["arms"].get(primary, {}).get("log_1_minus_r2") is None
    ]
    contrasts = {arm: {control: paired_contrast(rows, arm, control) for control in CONTROLS}
                 for arm in TRAINED}
    raw_decision = intersection_union(*(contrasts[primary][control]["decision"] for control in CONTROLS))
    decision = INCONCLUSIVE if missing_primary and raw_decision == SUPPORTED else raw_decision
    return {
        "contrasts": contrasts,
        "missing_primary_seeds": missing_primary,
        "n_available_primary": len(expected_roots) - len(missing_primary),
        "decision": decision,
    }


def retina_world(root, *, pool_episodes=180):
    spec = create_world_spec("SOW-1", root)

    # Match the locked N03 evaluator's streams at the registered G07 roots.
    def draw(stream, n, horizon, *, ood=False):
        ds = sample_episodes(spec, n, horizon, _rng(root, stream))
        rng = _rng(root, 16 + stream)
        sigma, rho = (0.8, 0.83) if ood else (0.65, 0.90)
        nuisance = np.empty((*ds.canonical_u.shape, len(retina.WIDTHS) - 1))
        nuisance[:, 0] = rng.normal(0, sigma, size=nuisance[:, 0].shape)
        for step in range(horizon):
            nuisance[:, step + 1] = (rho * nuisance[:, step]
                                    + sigma * np.sqrt(1 - rho**2) * rng.normal(size=nuisance[:, step].shape))
        pos = retina._positions(np.concatenate((ds.canonical_u[..., None], nuisance), axis=-1))
        obs = sum(retina._templates(pos[..., j], w) for j, w in enumerate(retina.WIDTHS))
        obs += rng.normal(0, retina.NOISE, size=obs.shape)
        return replace(ds, batch=replace(ds.batch, obs=obs))

    return (draw(1, pool_episodes, 5), draw(2, 160, 8), draw(3, 160, 5, ood=True))


def split_episodes(ds):
    return tuple(
        replace(ds, batch=ds.batch.slice_episodes(ix), canonical_u=ds.canonical_u[ix],
                raw_s=ds.raw_s[ix], nuisance=ds.nuisance[ix], echo=ds.echo[ix])
        for ix in episode_splits(ds.batch)
    )


def new_model(root, start, channels, n_actions):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3 * root + start)
        return DCJEPA(channels, n_actions)


@torch.no_grad()
def audit_conv():
    rng = np.random.default_rng(RC128_CONV_SEED)
    weights = rng.normal(size=(128, 15)) / np.sqrt(15)
    bias = 0.1 * rng.normal(size=128)
    with torch.random.fork_rng(devices=[]):
        conv = nn.Conv1d(1, 128, kernel_size=15, padding=7, dtype=torch.float64)
    conv.weight.copy_(torch.from_numpy(weights[:, None]))
    conv.bias.copy_(torch.from_numpy(bias))
    return conv.requires_grad_(False)


@torch.no_grad()
def encode_torch(fn, obs, dtype=torch.float32):
    return fn(torch.as_tensor(obs, dtype=dtype)).numpy()


class ArmUnavailable(RuntimeError):
    pass


def pooled_b2(train, pool):
    features = EpisodeBatch(pool(train.obs), train.actions, train.n_actions)
    b2 = DEFAULT_B2(n_landmarks=192, max_pca_dim=64)
    diagnostics = b2.fit(features)
    if diagnostics.status == "UNAVAILABLE":
        raise ArmUnavailable(f"B2 coordinate unavailable: {diagnostics.reason}")

    def encode(obs):
        return b2.encode(pool(obs).reshape(-1, features.obs_dim)).reshape(obs.shape[:-1])

    return b2, encode


@dataclass(frozen=True)
class ScoringPath:
    encode: object
    center: float
    scale: float
    gains: np.ndarray
    shifts: np.ndarray
    converged: bool

    def coordinates(self, batch):
        return (np.asarray(self.encode(batch.obs), dtype=np.float64) - self.center) / self.scale

    def observable(self, batch):
        z = self.coordinates(batch)
        a = batch.actions
        pairs = np.stack((a[:, :-1], a[:, 1:]), axis=-1).reshape(-1, 2)
        ops = [AffineOperator(g, d) for g, d in zip(self.gains, self.shifts, strict=True)]
        return observable_scores(z[:, :-1].ravel(), a.ravel(), z[:, 1:].ravel(),
                                 z[:, :-2].ravel(), pairs, z[:, 2:].ravel(), ops, batch.n_actions)

    def k5(self, dataset, gauge):
        batch = dataset.batch
        z = (np.asarray(self.encode(batch.obs[:, 0]), dtype=np.float64) - self.center) / self.scale
        for a in batch.actions[:, :5].T:
            z = self.gains[a] * z + self.shifts[a]
        target = dataset.canonical_u[:, 5]
        return float(np.mean((gauge[0] * z + gauge[1] - target)**2) / np.var(target))


class InvalidCoordinate(ValueError):
    pass


def fit_scoring_path(encode, train):
    m = np.asarray(encode(train.obs), dtype=np.float64)
    center, scale = float(m.mean()), float(m.std())
    if not isfinite(scale) or not isfinite(center) or scale < 1e-10:
        raise InvalidCoordinate("Frozen encoder is nonfinite or constant on D_train")
    z = (m - center) / scale
    chart = _initial_chart(z, TRAJ_CONFIG, clipped=True)
    fit = fit_trajectory_model(chart, z, train.actions, train.n_actions, TRAJ_CONFIG)
    anchor = float(fit.chart.h_inv(0.0))
    return ScoringPath(encode, center, scale, fit.slopes, fit.offsets + (1 - fit.slopes) * anchor, fit.converged)


def score_arm(encode, train, select, cert, eval_id, eval_ood):
    path = fit_scoring_path(encode, train.batch)
    gauge = metrics.fit_affine_gauge_z_to_u(path.coordinates(train.batch).ravel(), train.canonical_u.ravel())
    align = metrics.coordinate_alignment(path.coordinates(eval_id.batch).ravel(), eval_id.canonical_u.ravel())
    d_select, _ = path.observable(select.batch)
    _, r2_cert = path.observable(cert.batch)
    return {
        "log_1_minus_r2": log(max(1 - align["affine_r2"], 1e-12)),
        "eval_id_abs_corr": align["abs_corr"],
        "eval_id_k5_nmse": path.k5(eval_id, gauge),
        "eval_ood_k5_nmse": path.k5(eval_ood, gauge),
        "D_select": float(d_select) if isfinite(d_select) else None,
        "report_only": {"D_cert_B2_gate": {
            "r2": [float(v) if isfinite(v) else None for v in r2_cert],
            "approved": path.converged and all(v >= q for v, q in zip(r2_cert, CERT_THRESHOLDS, strict=True)),
        }},
        "trajls_converged": path.converged,
    }


def control_encoders(root, train, channels):
    model = new_model(root, 0, channels, train.n_actions)
    conv = audit_conv()
    b2 = None
    encoders = {}
    specs = (
        ("untrained_pool_B2", lambda obs: encode_torch(model.pool, obs)),
        ("rc128_B2", lambda obs: encode_torch(lambda x: conv_pool(x, conv), obs, torch.float64)),
    )
    for name, pool in specs:
        try:
            fitted_b2, encoder = pooled_b2(train, pool)
        except (ArmUnavailable, InvalidCoordinate) as exc:
            encoders[name] = {"status": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {exc}"}
        else:
            if name == "untrained_pool_B2":
                b2 = fitted_b2
            encoders[name] = encoder
    return b2, encoders


@torch.no_grad()
def audit_untrained():
    began = process_time()
    rows = []
    for root in ROOTS:
        started = process_time()
        pool, eval_id, eval_ood = retina_world(root)
        train, select, cert = split_episodes(pool)
        _, encoders = control_encoders(root, train.batch, 32)
        arms = {}
        for name, encode in encoders.items():
            if isinstance(encode, dict):
                arms[name] = encode
            else:
                try:
                    arms[name] = score_arm(encode, train, select, cert, eval_id, eval_ood)
                except (ArmUnavailable, InvalidCoordinate) as exc:
                    arms[name] = {"status": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {exc}"}
        rows.append({"root": root, "arms": arms, "cpu_seconds": process_time() - started})
    return {
        "path_id": PATH_ID, "design": "E-023", "nonreporting": True, "roots": ROOTS,
        "provenance": provenance_metadata(),
        "episodes": {name: {"n": n, "horizon": h} for name, n, h in (
            ("train", 108, 5), ("select", 36, 5), ("cert", 36, 5), ("eval_id", 160, 8), ("eval_ood", 160, 5))},
        "protocol": "Frozen encoder, D_train standardisation and LC2 C0 TrajLS; evaluator-only affine gauge fitted on D_train.",
        "arms": {name: {key: mean(row["arms"][name][key] for row in rows)
                        for key in ("log_1_minus_r2", "eval_id_abs_corr", "eval_id_k5_nmse", "eval_ood_k5_nmse")}
                 for name in CONTROLS},
        "report_only": {"D_cert_B2_gate_approval_rate": {
            name: mean(row["arms"][name]["report_only"]["D_cert_B2_gate"]["approved"] for row in rows)
            for name in CONTROLS
        }},
        "per_seed": rows,
        "paired": {k: v for k, v in paired_contrast(rows, *CONTROLS).items()
                   if k not in ("decision", "paired_t_verdict", "bootstrap_t_verdict")},
        "cpu_seconds": process_time() - began, **COUNTS,
    }


def emit(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def save_json(out, data):
    text = json.dumps(data, allow_nan=False, indent=2)
    with out.open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")


def reserve_output(out, initial_payload):
    save_json(out, initial_payload)


def write_json_atomic(out, data):
    text = json.dumps(data, allow_nan=False, indent=2) + "\n"
    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)


@dataclass(frozen=True)
class Config:
    lambda_nce: float
    tau: float
    weight_decay: float
    learning_rate: float
    channels: int = 32
    state_mode: str = "ep_ac"
    k_roll: int = 3

    def __post_init__(self):
        if not (all(isfinite(v) for v in (self.lambda_nce, self.tau, self.weight_decay, self.learning_rate))
                and min(self.tau, self.learning_rate) > 0 and min(self.lambda_nce, self.weight_decay) >= 0
                and self.channels in (32, 128) and self.state_mode in ("ep_ac", "orig") and self.k_roll in (1, 3)):
            raise ValueError("Invalid DC-JEPA configuration")


def read_sweep(path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    sizes = {"lambda_nce": 2, "tau": 2, "weight_decay": 2, "learning_rate": 1}
    if set(spec["base"]) != set(sizes) or set(spec["sweep"]) != set(sizes):
        raise ValueError("Sweep requires exactly lambda_nce, tau, weight_decay and learning_rate")
    base = Config(**spec["base"])
    configs = [base]
    for name, n_options in sizes.items():
        values = spec["sweep"][name]
        if len(values) != n_options or len(set(values)) != n_options or getattr(base, name) in values:
            raise ValueError(f"Sweep requires {n_options} distinct alternatives for {name}")
        configs.extend(replace(base, **{name: value}) for value in values)
    if any(config.lambda_nce == 0 for config in configs):
        raise ValueError("Zero NCE is reserved for the ablation")
    return configs


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class StepBudget:
    stage: str
    max_steps: int
    cpu_seconds: float
    phase_deadline: float
    began: float
    backward_passes: int = 0
    optimizer_steps: int = 0

    def check(self, *, step=False):
        if process_time() >= min(self.began + self.cpu_seconds, self.phase_deadline):
            raise BudgetExceeded(f"{self.stage}: CPU cap reached")
        if step and max(self.backward_passes, self.optimizer_steps) >= self.max_steps:
            raise BudgetExceeded(f"{self.stage}: step cap reached")

    def record(self):
        return {"stage": self.stage, "cpu_seconds": process_time() - self.began, "cpu_cap_seconds": self.cpu_seconds,
                "step_cap": self.max_steps, "backward_passes": self.backward_passes,
                "optimizer_steps": self.optimizer_steps}


def run_stage(name, steps, seconds, deadline, work, *, stage_out=None, partial=None, reraise=True):
    budget = StepBudget(name, steps, seconds, deadline, process_time())
    record = None
    try:
        budget.check()
        result = work(budget)
        budget.check()
        record = {**budget.record(), "status": "COMPLETED", "result": result, "error": None}
        return record
    except Exception as exc:
        record = {**budget.record(), "status": "FAILED",
                  "result": partial() if partial is not None else None,
                  "error": f"{type(exc).__name__}: {exc}"}
        if reraise:
            raise
        return record
    finally:
        emit(budget.record())
        if stage_out is not None and record is not None:
            write_json_atomic(stage_out, record)


@torch.no_grad()
def warm_start(model, b2, obs):
    x = model.features(torch.as_tensor(obs, dtype=model.conv.weight.dtype)).reshape(-1, 32)
    p = encode_torch(model.pool, obs).reshape(len(x), -1)
    target = b2.encode(p)
    design = np.column_stack((x.numpy().astype(np.float64), np.ones(len(x))))
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    direction = torch.as_tensor(coef[:-1], dtype=x.dtype)[None, :]
    weight = model.head.parametrizations.weight
    weight.original1.copy_(direction)
    weight.original0.copy_(direction.norm(dim=1, keepdim=True))
    model.head.bias.fill_(coef[-1])
    scale, offset = metrics.fit_affine_gauge_z_to_u(target, standardize(model.head(x)).numpy().ravel())
    gains, shifts = np.asarray([(op.a, op.b) for op in b2.operators_]).T
    delta = torch.as_tensor(gains - MIN_GAIN, dtype=x.dtype)
    model.alpha.copy_(torch.expm1(delta.clamp_min(torch.finfo(x.dtype).eps)).log())
    model.shift.copy_(torch.as_tensor(scale * shifts + (1 - gains) * offset))


def objective(model, obs, actions, config):
    return dc_jepa_loss(model(obs), actions, *model.operators(), model.decay_parameters(),
                        lambda_nce=config.lambda_nce, weight_decay=config.weight_decay, tau=config.tau,
                        state_mode=config.state_mode, k_roll=config.k_roll).total


def cosine_lr(base, step):
    return base * (0.1 + 0.45 * (1 + cos(pi * (step - 1) / (STEPS - 1))))


def run_start_steps(update, consider):
    consider(0)
    for step in range(1, STEPS + 1):
        if not update(step):
            return step
        if step % CHECK_INTERVAL == 0:
            consider(step)
    return None


def _fit_encoder(root, train, select, config, starts, budget, b2):
    phase = {"A1": "A", "A2": "A", "A3_sanity": "A", "A3_ablations": "A", "A3_n432": "A", "B": "B"}
    require_approval(phase[budget.stage])
    x = torch.as_tensor(train.obs, dtype=torch.float32)
    a = torch.as_tensor(train.actions, dtype=torch.long)
    best = None
    failures = []
    for start in range(starts):
        budget.check()
        model = new_model(root, start, config.channels, train.n_actions)
        if start == 0 and b2 is not None:
            warm_start(model, b2, train.obs)
        model.requires_grad_(True)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

        def update(step):
            budget.check(step=True)
            with torch.enable_grad():
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model, x, a, config)
                if not torch.isfinite(loss):
                    return False
                budget.check(step=True)
                budget.backward_passes += 1
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                budget.check()
                for group in optimizer.param_groups:
                    group["lr"] = cosine_lr(config.learning_rate, step)
                budget.optimizer_steps += 1
                optimizer.step()
            budget.check()
            return True

        def consider(step):
            nonlocal best
            budget.check()
            try:
                path = fit_scoring_path(lambda obs: encode_torch(model.raw, obs), train)
            except InvalidCoordinate:
                return
            d, _ = path.observable(select)
            budget.check()
            if path.converged and isfinite(d) and (best is None or d > best[0]):
                best = (float(d), start, step, {k: v.clone() for k, v in model.state_dict().items()})

        nonfinite_step = run_start_steps(update, consider)
        if nonfinite_step is not None:
            event = {"event": "nonfinite_loss", "start": start, "step": nonfinite_step}
            failures.append(event)
            emit({"stage": budget.stage, "root": root, "config": asdict(config), **event})
    if best is None:
        reason = "no_valid_D_select_candidate"
        emit({"stage": budget.stage, "root": root, "config": asdict(config), "event": reason})
        return None, {"fit_status": "FAILED", "failure_reason": reason, "failure_events": failures,
                      "selected_checkpoint": None}
    selected = new_model(root, best[1], config.channels, train.n_actions)
    selected.load_state_dict(best[3])
    return selected, {"fit_status": "FITTED", "failure_events": failures,
                      "selected_checkpoint": {"D_select": best[0], "start": best[1], "step": best[2]}}


def trained_seed(root, config, starts, budget, world, checkpoint=None):
    train, select, cert = split_episodes(world[0])
    budget.check()
    b2, encoders = control_encoders(root, train.batch, config.channels)
    model, fit = _fit_encoder(root, train.batch, select.batch, config, starts, budget, b2)
    budget.check()
    arms = {}
    if model is not None:
        encoders["trained_scalar"] = lambda obs: encode_torch(model.raw, obs)
        try:
            _, trained_pool = pooled_b2(train.batch, lambda obs: encode_torch(model.pool, obs))
        except (ArmUnavailable, InvalidCoordinate) as exc:
            arms["trained_pool_B2"] = {"status": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {exc}"}
        else:
            encoders["trained_pool_B2"] = trained_pool
    else:
        for name in TRAINED:
            arms[name] = {"status": "UNAVAILABLE", "reason": fit["failure_reason"]}
    for name, encode in encoders.items():
        if isinstance(encode, dict):
            arms[name] = encode
            continue
        budget.check()
        try:
            arms[name] = score_arm(encode, train, select, cert, world[1], world[2])
        except (ArmUnavailable, InvalidCoordinate) as exc:
            arms[name] = {"status": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {exc}"}
    if checkpoint is not None and model is not None:
        budget.check()
        with checkpoint.open("xb") as handle:
            torch.save({"root": root, "config": asdict(config), **fit,
                        "state_dict": model.state_dict()}, handle)
    return {"root": root, **fit, "arms": arms}


def choose_config(configs, budget):
    scores = []
    warm = {}

    def evaluate(config):
        seeds = []
        for root in A1_ROOTS:
            budget.check()
            train, select, _ = split_episodes(retina_world(root)[0])
            key = (root, config.channels)
            if key not in warm:
                model = new_model(root, 0, config.channels, train.batch.n_actions)
                warm[key], _ = pooled_b2(train.batch, lambda obs: encode_torch(model.pool, obs))
            _, fit = _fit_encoder(root, train.batch, select.batch, config, 1, budget, warm[key])
            seeds.append({"root": root, **fit})
        d = [seed["selected_checkpoint"]["D_select"] if seed["selected_checkpoint"] else None for seed in seeds]
        row = {"config": asdict(config), "per_seed": seeds,
               "mean_D_select": None if None in d else mean(d)}
        scores.append(row)
        return row

    eligible = [row for row in map(evaluate, configs) if row["mean_D_select"] is not None]
    if not eligible:
        return {"candidates": scores, "winner": None}
    best = max(eligible, key=lambda row: row["mean_D_select"])
    wide = evaluate(replace(Config(**best["config"]), channels=128))
    if wide["mean_D_select"] is not None and wide["mean_D_select"] > best["mean_D_select"]:
        best = wide
    return {"candidates": scores, "winner": best["config"]}


def pilot_decision(rows):
    failure = [row["root"] for row in rows if row["fit_status"] == "FAILED"]
    if failure:
        return {"primary_arm": None, "contrasts": {}, "halt": True, "halt_threshold": HALT_SD,
                "halt_reason": "incomplete_pilot", "failed_seeds": failure}
    eligible = [arm for arm in TRAINED
                if all(row["arms"].get(arm, {}).get("log_1_minus_r2") is not None for row in rows)]
    if not eligible:
        return {"primary_arm": None, "contrasts": {}, "halt": True, "halt_threshold": HALT_SD,
                "halt_reason": "no_complete_trained_arm"}
    primary = min(eligible, key=lambda arm: mean(row["arms"][arm]["log_1_minus_r2"] for row in rows))
    contrasts = {control: paired_contrast(rows, primary, control) for control in CONTROLS}
    if any(row["sd_log"] is None for row in contrasts.values()):
        return {"primary_arm": primary, "contrasts": contrasts, "halt": True, "halt_threshold": HALT_SD,
                "halt_reason": "incomplete_control_arm"}
    max_sd = max(row["sd_log"] for row in contrasts.values())
    return {"primary_arm": primary, "contrasts": contrasts, "max_sd_log": max_sd,
            "halt_threshold": HALT_SD, "halt": max_sd > HALT_SD}


FWD_CPU_SECONDS = {32: 0.0087890625, 128: 0.03515625}
D_SELECT_CPU_SECONDS = 0.318


def ensure_absent(*paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Output path already exists: {path}")


def timed_stage_cap(*groups, setup_cpu_seconds):
    # The 4× forward allowance does not include the separately timed C0 refit at each check.
    starts = sum(n for n, _ in groups)
    update = sum(n * STEPS * 4 * forward for n, forward in groups)
    selection = starts * (1 + STEPS // CHECK_INTERVAL) * D_SELECT_CPU_SECONDS
    return starts * STEPS, 5 * ceil((update + selection + setup_cpu_seconds) / 5)


def phase_a_caps(channels):
    c32, c128 = FWD_CPU_SECONDS[32], FWD_CPU_SECONDS[128]
    u = len(A1_ROOTS)
    return {
        "A1": timed_stage_cap((8 * u, c32), (u, c128), setup_cpu_seconds=49),
        "A2": timed_stage_cap((2 * len(A2_ROOTS), FWD_CPU_SECONDS[channels]), setup_cpu_seconds=55),
        "A3_sanity": timed_stage_cap((8 * len(A3_SANITY_ROOTS), c32), setup_cpu_seconds=20),
        "A3_ablations": timed_stage_cap((3 * len(A3_DIAGNOSTIC_ROOTS), c32), setup_cpu_seconds=40),
        "A3_n432": timed_stage_cap((len(A3_DIAGNOSTIC_ROOTS), 4 * c32), setup_cpu_seconds=20),
    }


def phase_a(sweep, out):
    approval = require_approval("A")
    marker, spec_hash = check_run_marker("A", approval)
    sweep_sha256 = sha256(sweep.read_bytes()).hexdigest()
    if sweep_sha256 != approval.get("sweep_sha256"):
        raise PermissionError(f"{PATH_ID}: Phase A sweep SHA-256 is not approved")
    configs = read_sweep(sweep)
    checkpoints = out.parent / f"{out.stem}_checkpoints"
    stages_dir = out.parent / f"{out.stem}_stages"
    ensure_absent(out, checkpoints, stages_dir)
    report = {
        "path_id": PATH_ID,
        "phase": "A",
        "status": "RUNNING",
        "decision_protocol": DECISION_PROTOCOL,
        "provenance": provenance_metadata(),
        "approval_sha256": spec_hash,
        "sweep_sha256": sweep_sha256,
        "stages": [],
        "A2": None,
        "frozen_config": None,
    }
    reserve_output(out, report)
    checkpoints.mkdir()
    stages_dir.mkdir()
    claim_run_marker(marker, "A", spec_hash)
    deadline = process_time() + 3600 * approval["approved_budget_cpu_h"]

    a1 = run_stage("A1", *phase_a_caps(128)["A1"], deadline, lambda b: choose_config(configs, b),
                   stage_out=stages_dir / "A1.json", reraise=False)
    report["stages"].append(a1)
    if a1["status"] == "FAILED":
        report["status"] = "FAILED"
        report["error"] = a1["error"]
        write_json_atomic(out, report)
        raise RuntimeError(a1["error"])
    if a1["result"]["winner"] is None:
        report["A2"] = {"halt": True, "halt_reason": "no_complete_A1_configuration"}
        report["status"] = "COMPLETED"
        write_json_atomic(out, report)
        return

    winner = Config(**a1["result"]["winner"])
    caps = phase_a_caps(winner.channels)
    a2_rows = []

    def run_a2(b):
        for root in A2_ROOTS:
            a2_rows.append(trained_seed(root, winner, 2, b, retina_world(root), checkpoints / f"{root}.pt"))
        return a2_rows

    a2 = run_stage("A2", *caps["A2"], deadline, run_a2,
                   stage_out=stages_dir / "A2.json", partial=lambda: a2_rows, reraise=False)
    report["stages"].append(a2)
    if a2["status"] == "FAILED":
        report["status"] = "FAILED"
        report["error"] = a2["error"]
        write_json_atomic(out, report)
        raise RuntimeError(a2["error"])

    pilot = pilot_decision(a2["result"])
    frozen_config = None if pilot["halt"] else {"training": asdict(winner), "primary_arm": pilot["primary_arm"]}
    report["A2"] = pilot
    report["frozen_config"] = frozen_config
    write_json_atomic(stages_dir / "A2_decision.json", {"A2": pilot, "frozen_config": frozen_config})
    write_json_atomic(out, report)

    diagnostic = replace(winner, channels=32)

    def sanity(b):
        rows = []
        for key in ("SOW1_s001", "SOW1_s008", "SOW6_abelian_s001", "SOW4_s001"):
            for root in A3_SANITY_ROOTS:
                b.check()
                world = sanity_world(root, key)
                rows.append({"world": key, **trained_seed(root, diagnostic, 2, b,
                             (world.train, world.eval_id, world.eval_ood))})
        return rows

    def ablate(b):
        variants = {"no_nce": {"lambda_nce": 0}, "orig_lstate": {"state_mode": "orig"}, "k_roll_1": {"k_roll": 1}}
        return {name: [trained_seed(root, replace(diagnostic, **options), 1, b, retina_world(root))
                       for root in A3_DIAGNOSTIC_ROOTS] for name, options in variants.items()}

    def n432(b):
        return [trained_seed(root, diagnostic, 1, b, retina_world(root, pool_episodes=720))
                for root in A3_DIAGNOSTIC_ROOTS]

    for name, fn in (("A3_sanity", sanity), ("A3_ablations", ablate), ("A3_n432", n432)):
        stage_record = run_stage(name, *caps[name], deadline, fn,
                                 stage_out=stages_dir / f"{name}.json", reraise=False)
        report["stages"].append(stage_record)
        write_json_atomic(out, report)

    failed_a3 = [s["stage"] for s in report["stages"] if s["status"] == "FAILED"]
    report["failed_stages"] = failed_a3
    report["status"] = "COMPLETED"
    write_json_atomic(out, report)


def phase_b(frozen, out):
    approval = require_approval("B")
    marker, spec_hash = check_run_marker("B", approval)
    payload = frozen.read_bytes()
    frozen_sha256 = sha256(payload).hexdigest()
    if frozen_sha256 != approval.get("frozen_config_sha256"):
        raise PermissionError(f"{PATH_ID}: Phase B frozen config SHA-256 is not approved")
    spec = json.loads(payload)
    if spec["phase"] != "A" or spec["path_id"] != PATH_ID or spec["A2"]["halt"]:
        raise ValueError("Phase B requires the frozen config from a non-halted Phase A")
    primary = spec["frozen_config"]["primary_arm"]
    config = Config(**spec["frozen_config"]["training"])
    if primary not in TRAINED or config.state_mode != "ep_ac" or config.k_roll != 3 or not config.lambda_nce:
        raise ValueError("Invalid confirmation arm or objective")

    checkpoints = out.parent / f"{out.stem}_checkpoints"
    seeds_dir = out.parent / f"{out.stem}_seeds"
    stage_out = out.parent / f"{out.stem}_stage.json"
    ensure_absent(out, checkpoints, seeds_dir, stage_out)
    report = {
        "path_id": PATH_ID,
        "phase": "B",
        "status": "RUNNING",
        "decision_protocol": DECISION_PROTOCOL,
        "provenance": provenance_metadata(),
        "approval_sha256": spec_hash,
        "primary_arm": primary,
        "frozen_config_sha256": frozen_sha256,
        "per_seed": [],
        "stage": None,
        "contrasts": None,
        "missing_primary_seeds": list(CONFIRMATION_ROOTS),
        "n_available_primary": 0,
        "decision": None,
    }
    reserve_output(out, report)
    checkpoints.mkdir()
    seeds_dir.mkdir()
    claim_run_marker(marker, "B", spec_hash)
    deadline = process_time() + 3600 * approval["approved_budget_cpu_h"]
    cap = timed_stage_cap((2 * len(CONFIRMATION_ROOTS), FWD_CPU_SECONDS[config.channels]), setup_cpu_seconds=120)
    rows = []

    def run_b(b):
        for root in CONFIRMATION_ROOTS:
            row = trained_seed(root, config, 2, b, retina_world(root), checkpoints / f"{root}.pt")
            rows.append(row)
            save_json(seeds_dir / f"{root}.json", row)
            report["per_seed"] = rows
            write_json_atomic(out, report)
        return rows

    stage = run_stage("B", *cap, deadline, run_b,
                      stage_out=stage_out, partial=lambda: rows, reraise=False)
    outcome = confirmation_decision(rows, primary)
    report.update({
        "stage": stage,
        "per_seed": rows,
        "contrasts": outcome["contrasts"],
        "missing_primary_seeds": outcome["missing_primary_seeds"],
        "n_available_primary": outcome["n_available_primary"],
        "decision": outcome["decision"],
        "status": "COMPLETED" if stage["status"] == "COMPLETED" else "FAILED",
        "error": stage["error"],
    })
    write_json_atomic(out, report)
    if stage["status"] == "FAILED":
        raise RuntimeError(stage["error"])


def gradient_smoke():
    approval = require_approval("SMOKE")
    marker, spec_hash = check_run_marker("SMOKE", approval)
    claim_run_marker(marker, "SMOKE", spec_hash)
    deadline = process_time() + 3600 * approval["approved_budget_cpu_h"]

    def check(budget):
        model = new_model(2302100, 0, 4, 2).double().requires_grad_(True)
        rng = torch.Generator().manual_seed(2302100)
        obs = torch.randn(4, 4, 12, dtype=torch.float64, generator=rng)
        actions = torch.arange(12).reshape(4, 3) % 2
        config = Config(0.5, 0.25, 1e-4, 1e-3)
        params = tuple(model.parameters())
        direction = [torch.randn(p.shape, dtype=p.dtype, generator=rng) / sqrt(p.numel()) for p in params]
        with torch.enable_grad():
            loss = objective(model, obs, actions, config)
            budget.check(step=True)
            budget.backward_passes += 1
            loss.backward()
        exact = sum(float((p.grad * d).sum()) for p, d in zip(params, direction, strict=True))
        eps = 1e-6
        with torch.no_grad():
            for p, d in zip(params, direction, strict=True):
                p.add_(d, alpha=eps)
            plus = float(objective(model, obs, actions, config))
            for p, d in zip(params, direction, strict=True):
                p.add_(d, alpha=-2 * eps)
            minus = float(objective(model, obs, actions, config))
        numerical = (plus - minus) / (2 * eps)
        if not np.isclose(exact, numerical, rtol=1e-3, atol=1e-5):
            raise RuntimeError(f"Directional derivative mismatch: autodiff {exact}, finite difference {numerical}")
        return {"autodiff": exact, "finite_difference": numerical}

    emit(run_stage("SMOKE", 1, 5, deadline, check))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("smoke")
    modes.add_parser("audit").add_argument("--output", required=True, type=Path)
    for mode, source in (("phase-a", "--sweep"), ("phase-b", "--frozen-config")):
        p = modes.add_parser(mode)
        p.add_argument(source, required=True, type=Path)
        p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        try:
            if args.mode == "audit":
                reserve_output(args.output, {"path_id": PATH_ID, "status": "RUNNING"})
                write_json_atomic(args.output, audit_untrained())
            elif args.mode == "phase-a":
                phase_a(args.sweep, args.output)
            elif args.mode == "phase-b":
                phase_b(args.frozen_config, args.output)
            else:
                gradient_smoke()
        except PermissionError as exc:
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
