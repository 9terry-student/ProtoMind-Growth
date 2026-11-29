"""Fresh DEV with actual operational stopping and measured source-to-target costs."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

from runner import CONTRACT, HERE, date, digest, put
import numpy as np
from scipy.stats import t

from core import A, Direct, Encoder, Rollout, direct_samples, rollout_prior, solve
from world import D, LAG, make, panel, perturb, safe_actions, setup, stream

ARMS = ("growing", "fixed", "erase_child", "source_ar", "source_kernel", "target_ar")
WORLDS = ("related", "unrelated")


def initialize(variant, obs, actions):
    if variant == "source_kernel":
        return Direct(obs, actions, "kernel_direct")
    if variant == "target_ar":
        modes = LAG * D
        decode = np.zeros((modes + 1, D))
        decode[-D-1:-1] = np.eye(D)
        enc = Encoder(np.zeros(D), np.full(D, .30), np.eye(modes), decode, "raw")
        return enc, np.zeros((A, modes+1, modes)), np.tile(np.eye(modes+1)*3.2, (A, 1, 1))
    return rollout_prior(obs, actions, "raw" if variant == "source_ar" else "predict")


def run_arm(root, kind, mode, source, source_actions, contexts, common_noise, acts, panels, norm):
    tick = process_time_ns()
    prior = initialize(mode, source, source_actions)
    source_cpu = process_time_ns() - tick
    cpu, env_cpu, eval_cpu = 0, 0, 0
    inherited = None if mode == "source_kernel" else prior[1].copy()
    total = 0 if mode == "target_ar" else len(source_actions)
    trajectories = []
    for life, (params, plan, probes) in enumerate(zip(contexts, acts, panels)):
        tick = process_time_ns()
        if mode == "source_kernel":
            model = prior
            model.current = model.base.copy()
            parent = None
        else:
            enc, _, penalty = prior
            model = Rollout(enc, inherited, penalty)
            parent = Rollout(enc, inherited, penalty)
        cpu += process_time_ns() - tick
        tick = process_time_ns()
        rng = np.random.default_rng(common_noise[life])
        env = make(params, rng)
        obs = [env.observe()]
        env_cpu += process_time_ns() - tick
        recent, margins, rows, local_curve = [], [], [], []
        pending_a, pending_b = [], []
        training = []
        stopped = False
        for i, a in enumerate(plan):
            tick = process_time_ns()
            should_validate = i % 12 >= 8
            h = np.array(obs[-LAG:])
            if len(h) == LAG:
                action = np.array([[a]])
                mu = model.forecast(h[None], action)[0, 0]
                anchor = parent.forecast(h[None], action)[0, 0] if (should_validate and mode in ("growing", "erase_child")) else mu
            else:
                mu, anchor = obs[-1], obs[-1]
            cpu += process_time_ns() - tick
            tick = process_time_ns()
            y = env.act(a)
            env_cpu += process_time_ns() - tick
            tick = process_time_ns()
            obs.append(y)
            total += 1
            if should_validate:
                pending_a.append(float(np.mean((mu-y)**2) / norm))
                pending_b.append(float(np.mean((anchor-y)**2) / norm))
            elif i >= LAG - 1 and mode != "source_kernel":
                model.feed(h, int(a), np.array(obs[-LAG:]))
                model.adapt()
            elif not should_validate and i % 12 == 7:
                # Respect the independent validation blocks. Direct uses matched
                # complete training subtrajectories through the end of this fit.
                chunks = np.array(obs[max(0, i-7):i+2])
                recent_actions = plan[max(0, i-7):i+1]
                training.extend(direct_samples(chunks, recent_actions, horizon=6, stride=1))
                x = model.join(np.concatenate([model.features(h, aa) for h, aa, _, _ in training]))
                z = (np.concatenate([y for _, _, y, _ in training]) - model.mean) / model.scale
                model.current = solve(x, z, model.precision, model.base)
            if i % 12 == 11:
                recent.append(float(np.mean(pending_a)))
                margins.append(float(np.mean(pending_b) - recent[-1]))
                pending_a, pending_b = [], []
                stopped = len(recent) >= 2 and max(recent[-2:]) <= .18
                local_curve.append([i+1, recent[-1], total, (cpu + source_cpu)/1e6])
            cpu += process_time_ns() - tick
            rows.append({"action": int(a), "obs": y.tolist(), "predict": mu.tolist(), "validation": should_validate})
            if stopped:
                break
        tick = process_time_ns()
        accepted = mode in ("growing", "erase_child") and len(margins) >= 2 and np.mean(margins[-2:]) > .03
        if accepted and mode == "growing":
            inherited = np.array([op.matrix for op in model.ops]) + model.delta
        memory = model.active_bytes()
        state = model.state() if mode != "source_kernel" else {"base": model.base.tolist(), "current": model.current.tolist()}
        cpu += process_time_ns() - tick
        tick = process_time_ns()
        x, a, y = probes["unseen"]
        yhat = model.forecast(x, a)
        risk = float(np.mean((yhat-y)**2) / norm)
        eval_cpu += process_time_ns() - tick
        trajectories.append({"life": life, "n": len(rows), "stop": stopped, "censored": not stopped,
                            "risk": risk, "goal_met": stopped and risk <= .20, "validated_child": accepted,
                            "validation_loss": recent, "gain": margins, "rows": rows, "memory_bytes": memory,
                            "state": state, "cumulative_curve": local_curve, "cpu_cumulative": cpu+source_cpu,
                            "obs_cumulative": total})
    return {"trajectory": trajectories, "source_cpu": source_cpu, "cpu": cpu+source_cpu,
            "env_cpu": env_cpu, "evaluator_cpu": eval_cpu, "total_obs": total, "source_obs": 0 if mode == "target_ar" else 480,
            "mean_risk": float(np.mean([v["risk"] for v in trajectories])),
            "stop_fraction": float(np.mean([v["stop"] for v in trajectories])),
            "goal_fraction": float(np.mean([v["goal_met"] for v in trajectories])),
            "last_memory": memory}


def root_trial(root):
    result = {}
    for kind in WORLDS:
        seq, rng, base, forbidden = setup(root, 4141, kind)
        env = make(base, np.random.default_rng(seq.spawn(1)[0]))
        source_actions = safe_actions(rng, 480, forbidden)
        source = stream(env, source_actions)
        shared = perturb(base, rng, .09, kind)
        contexts = [perturb(shared, rng, .05, "related") for _ in range(4)]
        plans = [safe_actions(rng, 72, forbidden) for _ in contexts]
        test = np.random.default_rng(seq.spawn(1)[0])
        probes = [panel(params, test, forbidden, count=8) for params in contexts]
        seeds = seq.spawn(len(contexts))
        norm = .05  # Common sensor units, available even to the target-only learner.
        arms = {arm: run_arm(root, kind, arm, source, source_actions, contexts, seeds, plans, probes, norm)
                for arm in ARMS}
        for life in range(4):
            samples = [a["trajectory"][life]["rows"] for a in arms.values()]
            shared_prefix = min(map(len, samples))
            witness = [(r["action"], r["obs"]) for r in samples[0][:shared_prefix]]
            assert all([(r["action"], r["obs"]) for r in b[:shared_prefix]] == witness for b in samples)
        result[kind] = {"arms": arms, "source": source.tolist(), "source_actions": source_actions.tolist(),
                        "independent_panel": [{k: [v.tolist() for v in vals] for k, vals in p.items()} for p in probes]}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("main_result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.main_result.read_bytes())
    needed = {"Call-block", "Call-unrelated", "Call-random", "Call-restoration"}
    assert result["stage"] == "rep" and needed <= {r["label"] for r in result["endpoints"] if r["status"] == "support"}
    contract = HERE / "LIFETIME_DEV_CONTRACT.json"
    spec = json.loads(contract.read_bytes())
    old = json.loads(CONTRACT.read_bytes())
    lo, hi = spec["roots"]
    assert not any(u <= k <= v for u, v in [*old["protected"], *old["roots"].values()] for k in range(lo, hi+1))
    args.output.mkdir(parents=True)
    fingerprints = {f: digest(HERE / f) for f in ("world.py", "core.py", "runner.py", "lifetime.py", contract.name)}
    put(args.output / "PROVENANCE.json", {"id": spec["id"], "roots": spec["roots"], "started_kst": date(),
                                         "freeze": fingerprints, "gate_sha256": digest(args.main_result)})
    data, witness = [], {}
    for root in range(lo, hi+1):
        try:
            raw = root_trial(root)
            p = args.output / f"root-{root}.json"
            put(p, raw)
            data.append(raw)
            witness[root] = digest(p)
        except BaseException:
            import traceback
            put(args.output / f"FAILURE-{root}.json", {"trace": traceback.format_exc(), "at": date()})
            raise
    desc = {world: {arm: {k: float(np.mean([r[world]["arms"][arm][k] for r in data])) for k in
                          ("mean_risk", "total_obs", "source_obs", "cpu", "goal_fraction", "stop_fraction", "last_memory")}
                    for arm in ARMS} for world in WORLDS}
    tests = {}
    for base in ("source_ar", "source_kernel"):
        tests[base] = {}
        for metric in ("mean_risk", "total_obs", "cpu"):
            s = np.array([r["related"]["arms"][base][metric] - r["related"]["arms"]["growing"][metric] for r in data])
            err = t.ppf(1-.05/12, len(s)-1) * s.std(ddof=1) / np.sqrt(len(s))
            tests[base][metric] = [float(s.mean()), float(s.mean()-err), float(s.mean()+err)]
    put(args.output / "COMPLETE.json", {"id": spec["id"], "n": len(data), "finished_kst": date(),
                                        "witnesses": witness, "effects": tests, "means": desc})


if __name__ == "__main__":
    main()
