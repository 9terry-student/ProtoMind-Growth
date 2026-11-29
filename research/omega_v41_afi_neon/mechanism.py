"""Independent recurrence stability and a bounded function-guided query test."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

from runner import CONTRACT, HERE, date, digest, put
import numpy as np
from scipy.stats import t

from core import A, LAG, Rollout, add_bias, windows
from main_study import prepare, measure
from world import main_world, make, panel, perturb, safe_actions, setup, stream


def fit_few(m, obs, actions):
    if isinstance(m, Rollout):
        for i in range(LAG - 1, len(actions)):
            m.feed(obs[i-LAG+1:i+1], actions[i], obs[i-LAG+2:i+2])
        m.adapt()
    else:
        m.adapt(obs, actions)


def clip_maps(m, source):
    state = m.enc.encode(windows(source))
    cov = np.cov(state.T)
    cov += np.eye(cov.shape[0]) * (.06 * np.mean(np.diag(cov)))
    vals, vecs = np.linalg.eigh(cov)
    mat = (vecs / np.sqrt(vals)) @ vecs.T
    inv = (vecs * np.sqrt(vals)) @ vecs.T
    max_norm = []
    for i, o in enumerate(m.ops):
        live = o.matrix + m.delta[i]
        u, s, vt = np.linalg.svd(inv @ live[:-1] @ mat, full_matrices=False)
        max_norm.append(float(s[0]))
        live[:-1] = mat @ ((u * np.minimum(s, .97)) @ vt) @ inv
        m.delta[i] = live - o.matrix
        assert np.linalg.norm(inv @ live[:-1] @ mat, 2) <= .970000001
    return max_norm


def stability(root, case):
    src, sa, obs, ta, tests, design, _, env_cpu = main_world(root, case)
    n = .05
    tab = {}
    for label, mode in (("functional", "functional"), ("contracted", "functional"), ("ridge", "functional"),
                        ("kernel", "kernel_direct"), ("multitask", "multitask")):
        tick = process_time_ns()
        model = prepare(mode, src, sa, None)
        source_cpu = process_time_ns() - tick
        tick = process_time_ns()
        if label == "ridge":
            model.g *= 3.2
        fit_few(model, obs[:13], ta[:12])
        prior_norms = clip_maps(model, src) if label == "contracted" else None
        cpu = process_time_ns() - tick
        tick = process_time_ns()
        scores = measure(model, tests, n, False)
        tab[label] = {"metrics": scores, "source_cpu": source_cpu, "target_cpu": cpu,
                      "eval_cpu": process_time_ns()-tick, "original_norms": prior_norms}
    to_list = lambda b: {k: [v.tolist() for v in obj] for k, obj in b.items()}
    return {"arms": tab, "source_obs": src.tolist(), "source_actions": sa.tolist(), "obs": obs[:13].tolist(),
            "actions": ta[:12].tolist(), "independent_panel": to_list(tests), "design": design, "env_cpu": env_cpu}


def get_pretrained(root, case):
    seq, random, base, forbidden = setup(root, 4177, case)
    seeds = seq.spawn(4)
    trainer = make(base, np.random.default_rng(seeds[0]))
    sa = safe_actions(random, 240, forbidden)
    source = stream(trainer, sa)
    tick = process_time_ns()
    source_model = prepare("functional", source, sa, None)
    cpu = process_time_ns() - tick
    law = perturb(base, random, .12, case)
    newborn_env = make(law, np.random.default_rng(seeds[1]))
    ba = safe_actions(random, 36, forbidden)
    birth = stream(newborn_env, ba)
    tick = process_time_ns()
    new = Rollout.restore(source_model.state())
    fit_few(new, birth[:25], ba[:24])
    history = windows(birth)[22:34]
    future = ba[24:36, None]
    y = birth[25:37]
    before = source_model.forecast(history, future)[:, 0]
    after = new.forecast(history, future)[:, 0]
    delta = float(np.mean((before-y)**2 - (after-y)**2) / .05)
    cpu += process_time_ns() - tick
    return new, source_model, law, forbidden, seeds[2:], delta, source, sa, birth, ba, cpu


def ask(root, case):
    child, base, law, forbidden, seeds, birth_gain, source, sa, birth, ba, source_cpu = get_pretrained(root, case)
    validated = birth_gain > .03
    plans = np.random.default_rng(seeds[1]).integers(A, size=16)
    test = panel(law, np.random.default_rng(seeds[1]), forbidden, count=6)
    out = {}
    for mode in ("functional_query", "blocked_query", "info", "use_info"):
        w = make(law, np.random.default_rng(seeds[0]))
        obs = [w.observe()]
        m = Rollout.restore(base.state())
        if validated:
            for dst, origin, delta in zip(m.ops, child.ops, child.delta):
                dst.matrix = origin.matrix + delta
        core_cpu, env_cpu = 0, 0
        rows = []
        for i, fallback in enumerate(plans):
            tick = process_time_ns()
            a, scores = int(fallback), None
            if i >= 8:
                history = np.array(obs[-LAG:])
                x = add_bias(m.enc.encode(history))
                vv = np.linalg.solve(m.g, np.tile(x, (A, 1, 1)).transpose(0, 2, 1))[:, :, 0]
                var = vv @ x
                info = np.log1p(var)
                if mode == "functional_query" and validated:
                    h = np.repeat(history[None], A, 0)
                    old = base.forecast(h, np.arange(A)[:, None])[:, 0]
                    proposal = child.forecast(h, np.arange(A)[:, None])[:, 0]
                    scores = np.mean((old-proposal)**2, axis=1)
                elif mode == "use_info":
                    hx = add_bias(m.enc.encode(windows(np.array(obs[-8:]))))
                    scores = np.mean((vv @ hx.T)**2, axis=1) / (1+var)
                else:
                    scores = info
                a = int(np.argmax(scores))
            core_cpu += process_time_ns() - tick
            tick = process_time_ns()
            y = w.act(a)
            env_cpu += process_time_ns() - tick
            tick = process_time_ns()
            obs.append(y)
            if i >= LAG - 1:
                m.feed(np.array(obs[-LAG-1:-1]), a, np.array(obs[-LAG:]))
                m.adapt()
            core_cpu += process_time_ns() - tick
            rows.append({"action": a, "default": int(fallback), "y": y.tolist(),
                         "score": None if scores is None else scores.tolist()})
        tick = process_time_ns()
        risk = measure(m, test, .05, False)
        out[mode] = {"risk": risk, "trace": rows, "final": m.state(), "target_cpu": core_cpu,
                     "env_cpu": env_cpu, "eval_cpu": process_time_ns() - tick}
    assert out["blocked_query"]["trace"] == out["info"]["trace"]
    return {"source_cpu": source_cpu, "admitted": validated, "alignment_gain": birth_gain, "arms": out,
            "source_obs": source.tolist(), "source_actions": sa.tolist(), "birth_obs": birth.tolist(), "birth_actions": ba.tolist(),
            "panel": {k: [v.tolist() for v in cells] for k, cells in test.items()}}


def effects(r):
    s, q = r["stability"], r["inquiry"]
    def direct(case, arm):
        return s[case]["arms"][arm]["metrics"]["long"]["risk"]
    def qry(arm):
        return q["related"]["arms"][arm]["risk"]["unseen"]["risk"]
    return [np.mean([direct(c, b)-direct(c, "contracted") for c in ("remap", "unrelated")]) for b in ("functional", "ridge")] + [
        direct("related", "functional")-direct("related", "contracted")] + [
        qry(b)-qry("functional_query") for b in ("info", "use_info", "blocked_query")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("primary", type=Path)
    p.add_argument("life", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    pri = json.loads(a.primary.read_bytes())
    assert pri["stage"] == "rep" and sum(t["status"] == "support" for t in pri["endpoints"] if t["label"].startswith("Call-")) == 4
    life = json.loads(a.life.read_bytes())
    assert life["n"] == 32
    witness = json.loads((a.life.parent / "root-141401.json").read_bytes())
    assert any(x["validated_child"] for v in witness.values() for x in v["arms"]["growing"]["trajectory"])
    lock = HERE / "MECHANISM_DEV_CONTRACT.json"
    spec = json.loads(lock.read_bytes())
    c = json.loads(CONTRACT.read_bytes())
    lo, hi = spec["roots"]
    assert not any(i <= r <= j for i,j in [*c["roots"].values(), *c["protected"], [141401,141432]] for r in range(lo,hi+1))
    a.output.mkdir(parents=True)
    put(a.output/"PROVENANCE.json", {"id": spec["id"], "roots": spec["roots"], "started_kst": date(),
                                    "freeze": {f:digest(HERE/f) for f in ("mechanism.py", "runner.py", "core.py", "world.py", "main_study.py", lock.name)},
                                    "primary_sha": digest(a.primary), "life_sha": digest(a.life)})
    all_rows, witness = [], {}
    for root in range(lo,hi+1):
        try:
            rec = {"stability": {case: stability(root,case) for case in spec["stability"]["worlds"]},
                   "inquiry": {case: ask(root,case) for case in spec["inquiry"]["worlds"]}}
            file = a.output/f"root-{root}.json"
            put(file, rec)
            witness[root] = digest(file)
            all_rows.append(rec)
        except BaseException:
            import traceback
            put(a.output/f"FAILURE-{root}.json", {"at":date(),"trace":traceback.format_exc()})
            raise
    comparisons = [spec["stability"]["endpoints"][i] for i in (0,2,1)] + spec["inquiry"]["endpoints"]
    effects_arr = np.array([effects(r) for r in all_rows])
    mean = effects_arr.mean(axis=0)
    width = t.ppf(1-.05/12,len(all_rows)-1)*effects_arr.std(axis=0,ddof=1)/np.sqrt(len(all_rows))
    data = {name: {"floor": floor, "mean": float(mu), "simultaneous": [float(mu-e),float(mu+e)]}
            for (name,_,floor),mu,e in zip(comparisons,mean,width)}
    stability_means = {case: {arm: float(np.mean([r["stability"][case]["arms"][arm]["metrics"]["long"]["risk"] for r in all_rows]))
                              for arm in all_rows[0]["stability"][case]["arms"]} for case in spec["stability"]["worlds"]}
    inquiry = {case: {"admitted": float(np.mean([r["inquiry"][case]["admitted"] for r in all_rows])),
                      "mean_score": {arm: float(np.mean([r["inquiry"][case]["arms"][arm]["risk"]["unseen"]["risk"] for r in all_rows]))
                                     for arm in all_rows[0]["inquiry"][case]["arms"]},
                      "same_intervention_fractions": float(np.mean([
                          (u["action"] == v["action"]) for r in all_rows for u,v in zip(
                              r["inquiry"][case]["arms"]["functional_query"]["trace"][8:],
                              r["inquiry"][case]["arms"]["info"]["trace"][8:])]))} for case in spec["inquiry"]["worlds"]}
    put(a.output/"COMPLETE.json", {"id": spec["id"], "n": len(all_rows), "finished": date(), "witnesses": witness,
                                  "effects": data, "stability": stability_means, "inquiry": inquiry})


if __name__ == "__main__":
    main()
