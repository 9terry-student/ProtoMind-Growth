"""Archive-only input staging, paired forecasts and merge for the fixed eight Q1 environments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile

import numpy as np

from direct_run import (HEADS, STEPS, W_T, code_identity, digest, direct_support, jwrite,
                        levels_and_variance, load_model, meter, model_digest, model_inputs,
                        node_levels, npwrite, runtime, score, tensor_digest)
from q2_dev import configure

MODEL = "276001"
PROBES = (64, 65, 80, 81, 96, 97, 112, 113)
ARMS = ("P", "R", "D_concat", "D_reset")
STRATA = {("W1", "BASE28"): 3, ("W1", "KAGGLE"): 1, ("W2", "KAGGLE"): 2,
          ("W2", "COLAB1"): 1, ("W2", "COLAB2"): 1}
ARCHIVE = {"BASE28": "SRPD_KAGGLE_BASE28.zip", "KAGGLE": "SRPD_KAGGLE_DELTA.zip",
           "COLAB1": "SRPD_COLAB1_DELTA.zip", "COLAB2": "SRPD_COLAB2_DELTA.zip"}
SALT = "PM-ASTRA-R006-Q2-DIRECT-8-v1|"


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def content_sha(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def preassign(inventory):
    with inventory.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 64 or len({r["env_tag"] for r in rows}) != 64:
        raise ValueError("expected the audited 64-environment inventory")
    choices = []
    for (family, role), number in STRATA.items():
        candidates = [r for r in rows if (r["family"], r["archive_role"]) == (family, role) and r["status"] == "VALID"]
        ranks = [(hashlib.sha256((SALT + r["env_tag"]).encode()).hexdigest(), r) for r in candidates]
        if len(ranks) < number:
            raise ValueError(f"not enough archived inputs in {family}/{role}")
        for rank, row in sorted(ranks, key=lambda x: x[0])[:number]:
            choices.append(dict(env=row["env_tag"], family=family, archive=ARCHIVE[role], role=role, rank=rank,
                                store_sha256=row["store_sha256"], ledger_head=row["ledger_head"],
                                checkpoint_sha256=row["checkpoint_sha256"]))
    return dict(cohort="Q1_REUSE_FOLLOWUP", evidence="EXPLORATORY_DEV", model=MODEL, probes=list(PROBES),
                approval_scope="8 existing environments, archived input only", choices=choices,
                inventory_sha256=digest(inventory))


def extract_public(archive, choice):
    prefix = "envs/" + choice["env"] + "/"
    capacity = (3, 16, len(PROBES))
    with archive.open(prefix + "ENV_RESULT.json") as f:
        raw = f.read()
    checkpoint = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != choice["checkpoint_sha256"] or
            content_sha(checkpoint["body"]) != checkpoint["sha256"]):
        raise ValueError("archived result failed Q1 identity")
    body = checkpoint["body"]
    if body["ledger_head"] != choice["ledger_head"] or body["store_sha256"] != choice["store_sha256"]:
        raise ValueError("archive result bindings differ from audited inventory")
    scored = {r["token"]: r for r in body["rows"] if r["stage"] == "TEST" and r["grid"] in PROBES}
    if len(scored) != np.prod(capacity):
        raise ValueError("incomplete archived TEST score slice")
    Q, truth = np.zeros((*capacity, 5, 3)), np.full(capacity, np.nan)
    query_hashes = np.full(capacity, "", dtype="U64")
    tail, evaluated, sealed = None, None, False
    with archive.open(prefix + "ledger.jsonl") as f:
        for line in f:
            record = json.loads(line)
            tail = record["sha256"]
            event = record["body"]
            payload = event["payload"]
            if event["type"] == "test_sealed":
                sealed = payload["n_test"] == 3072
            if event["type"] == "evaluation":
                evaluated = payload
            if event["type"] != "commit" or payload["token"] not in scored:
                continue
            query = payload["views"]["query"]
            row = scored[payload["token"]]
            if (payload["stage"] != "TEST" or set(query) != {"g", "law_slot", "grid", "obs", "acts", "nu"} or
                    (str(query["g"]), query["law_slot"], query["grid"], query["nu"]) !=
                    (str(row["g"]), row["law_slot"], row["grid"], row["nu"])):
                raise ValueError("TEST forecast is not bound to its archived evaluated row")
            qh = content_sha(query)
            if qh != payload["prediction"]["qh"]:
                raise ValueError("query identity differs from the committed forecast")
            ix = int(query["g"]), query["law_slot"], PROBES.index(query["grid"])
            if query_hashes[ix]:
                raise ValueError("duplicate TEST query")
            obs, act = np.asarray(query["obs"]), np.asarray(query["acts"])
            Q[ix][:, 0] = obs
            Q[ix][:4, 1], Q[ix][:4, 2] = act, obs[1:]
            truth[ix], query_hashes[ix] = row["m"], qh
    if (not sealed or tail != choice["ledger_head"] or not np.isfinite(truth).all() or
            evaluated is None or evaluated["rows_sha256"] != content_sha(body["rows"])):
        raise ValueError("TEST archive lacks complete bound GL256 evidence")
    return Q, truth, query_hashes


def store_slice(archive, choice, query_hashes):
    h = hashlib.sha256()
    with tempfile.SpooledTemporaryFile(max_size=8 << 20) as store:
        with archive.open(f"envs/{choice['env']}/store.npz") as f:
            while chunk := f.read(4 << 20):
                h.update(chunk)
                store.write(chunk)
        if h.hexdigest() != choice["store_sha256"]:
            raise ValueError("frozen store digest mismatch")
        store.seek(0)
        with np.load(store, allow_pickle=False) as z:
            ids = {qh: i for i, qh in enumerate(z["qh"])}
            index = np.vectorize(ids.__getitem__, otypes=[int])(query_hashes)
            model = list(z["models"]).index(MODEL)
            # Source order o_last/zero/BL1/K1/K2/Mix. Move T before lane and probe.
            level = z["levels"][index, model][..., [5, 3, 4]].transpose(0, 3, 1, 2, 4)
            rel = z["F"][index, model].transpose(0, 3, 1, 2, 4)
            wbar = z["wbar"][index, model].transpose(0, 3, 1, 2)
    return level, rel + level[..., 0, None], wbar


def stage(args):
    configure(args.package)
    from stage0a.common import probe_node_grid

    plan = preassign(args.inventory)
    marker = args.inputs / "ASSIGNMENT.json"
    if marker.exists() and read_json(marker) != plan:
        raise ValueError("cannot change the frozen cohort in place")
    if not marker.exists():
        jwrite(marker, plan)
    nodes, W = probe_node_grid(128, 32)
    for choice in plan["choices"]:
        env = choice["env"]
        public = args.inputs / f"{env}.public.npz"
        target = args.inputs / f"{env}.evaluator.npz"
        if public.exists() and target.exists():
            with np.load(target, allow_pickle=False) as stored:
                if json.loads(stored["meta"].item())["public_sha256"] != digest(public):
                    raise ValueError(f"input readback mismatch for {env}")
            continue
        started = time.process_time(), time.perf_counter()
        with ZipFile(args.archives / choice["archive"]) as archive:
            Q, truth, qh = extract_public(archive, choice)
            level, P_nodes, wbar = store_slice(archive, choice, qh)
        meta = dict(choice=choice, model=MODEL, probes=PROBES, cohort=plan["cohort"])
        npwrite(public, dict(Q=Q, qh=qh, W=W[list(PROBES)], nodes=nodes[list(PROBES)]), meta)
        npwrite(target, dict(truth=truth, archived_P=level, archived_P_mix_nodes=P_nodes, archived_wbar=wbar),
                dict(**meta, public_sha256=digest(public), cpu_s=time.process_time()-started[0],
                     wall_s=time.perf_counter()-started[1]))
        print(f"{env}: archived TEST prepared", flush=True)


def support_entry(folder, entry, choice):
    """Only accept original support whose lossless archive location and digest are recorded."""
    support = folder / entry["file"]
    if (entry["env"] != choice["env"] or entry["store_sha256"] != choice["store_sha256"] or
            not entry["archived_member"] or digest(support) != entry["sha256"]):
        raise ValueError(f"support provenance mismatch for {choice['env']}")
    with np.load(support, allow_pickle=False) as z:
        if set(z.files) != {"S"}:
            raise ValueError(f"unexpected support fields in {support.name}")
        S = z["S"]
    if S.dtype != np.float64 or S.shape != (3, 16, 24, 3) or not np.isfinite(S).all():
        raise ValueError(f"invalid archived support at {support}")
    return S


def forecast_job(choice, args, theta_records, support_records, torch, u, ev):
    from d_reset import adaptation

    env = choice["env"]
    if env not in support_records:
        print(f"{env}: SKIP_MISSING_ARCHIVED_SUPPORT", flush=True)
        return
    theta = args.theta / f"{choice['family']}_theta.pt"
    if digest(theta) != theta_records[theta.name]:
        raise ValueError("model differs from registered frozen checkpoint")
    public = args.inputs / f"{env}.public.npz"
    path = args.out / f"{env}_m{MODEL}.forecast.npz"
    entry = support_records[env]
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            identity = json.loads(existing["meta"].item())["identity"]
            shapes = {existing[arm].shape for arm in ARMS}
            if shapes != {(3, len(STEPS), 16, len(PROBES), len(HEADS), 32)}:
                raise ValueError(f"invalid forecast shapes at {path}")
        if (identity["public_sha256"] != digest(public) or identity["support_sha256"] != entry["sha256"] or
                identity["code"] != full_code_identity() or identity["theta_sha256"] != digest(theta)):
            raise ValueError(f"incompatible prior forecast {path}")
        print(f"{env}: retained", flush=True)
        return

    S = torch.from_numpy(support_entry(args.support.parent, entry, choice))
    with np.load(public, allow_pickle=False) as z:
        Q, nodes = torch.from_numpy(z["Q"]), torch.from_numpy(z["nodes"])
    if np.any(Q.numpy()[..., -1, 1:] != 0.) or Q.shape != (3, 16, len(PROBES), 5, 3):
        raise ValueError("query data violates the public schema")
    started = time.process_time(), time.perf_counter()
    model = load_model(torch, u, theta)
    frozen = model_digest(model)
    result = {arm: np.empty((3, len(STEPS), 16, len(PROBES), len(HEADS), 32)) for arm in ARMS}
    costs, lineage = {}, {}
    par = None
    with torch.no_grad():
        for g in range(3):
            for ti, T in enumerate(STEPS):
                lengths = (24,) * g + (T,)
                direct = direct_support(S, g, T)
                cell = f"G{g + 1}.T{T}"
                lineage[cell] = dict(lengths=lengths, unique=16*sum(lengths), exposures=16*sum(lengths),
                                     direct_sha256=tensor_digest(direct.numpy()))
                for arm in ARMS if g else ("P",):
                    with meter(costs, f"{cell}.{arm}.adapt"):
                        if arm == "D_reset":
                            bundle, _ = adaptation(model, direct, lengths)
                        else:
                            x = direct if arm == "D_concat" else S[g, :, :T]
                            bundle, _ = model.adapt(x, par if arm == "P" else None)
                    with meter(costs, f"{cell}.{arm}.nodes"):
                        result[arm][g, ti] = node_levels(model, u, ev, bundle, Q[g], nodes)
                    if arm == "P" and T == 24:
                        next_parent = bundle.parent
                if g == 0:
                    for arm in ARMS[1:]:
                        result[arm][g, ti] = result["P"][g, ti]
            par = next_parent
    if model_digest(model) != frozen or any(not np.isfinite(x).all() for x in result.values()):
        raise ValueError("invalid forecast or changed model weights")
    identity = dict(code=full_code_identity(), public_sha256=digest(public), support_sha256=entry["sha256"],
                    theta_sha256=digest(theta), model=MODEL, env=env)
    meta = dict(identity=identity, lineage=lineage, runtime=runtime(torch), optimizer_steps=0, costs=costs,
                cpu_s=time.process_time()-started[0], wall_s=time.perf_counter()-started[1])
    npwrite(path, result, meta)
    print(f"{env}: committed", flush=True)


def full_code_identity():
    return {**code_identity(), "followup.py": digest(Path(__file__))}


def forecast(args):
    plan = read_json(args.inputs / "ASSIGNMENT.json")
    selected = [c for c in plan["choices"] if not args.envs or c["env"] in args.envs]
    if args.envs and set(args.envs) != {c["env"] for c in selected}:
        raise ValueError("forecast cohort is limited to the eight assigned environments")
    if args.support is None:
        for c in selected:
            print(f"{c['env']}: SKIP_MISSING_ARCHIVED_SUPPORT")
        return
    if args.theta is None or args.dev_provenance is None:
        raise ValueError("--theta and --dev-provenance are required with existing support")
    _, torch, u, ev = model_inputs(args.package)
    support = read_json(args.support)
    theta = read_json(args.dev_provenance)["theta"]
    for choice in selected:
        forecast_job(choice, args, theta, support, torch, u, ev)


def merge(args):
    plan = read_json(args.inputs / "ASSIGNMENT.json")
    outcomes = {}
    for choice in plan["choices"]:
        env = choice["env"]
        public = args.inputs / f"{env}.public.npz"
        target = args.inputs / f"{env}.evaluator.npz"
        result = args.out / f"{env}_m{MODEL}.forecast.npz"
        with np.load(target, allow_pickle=False) as z, np.load(public, allow_pickle=False) as p:
            metadata = json.loads(z["meta"].item())
            public_hash = digest(public)
            if public_hash != metadata["public_sha256"] or metadata["choice"] != choice:
                raise ValueError(f"archive inputs no longer match for {env}")
            truth, archive_P, W = z["truth"], z["archived_P"], p["W"]
            archive_w = z["archived_wbar"] * W_T[None, :, None, None]
            row = dict(status="ARCHIVED_P_ONLY_MISSING_SUPPORT", archived_P=score(archive_P, truth, archive_w),
                       provenance=metadata, evaluator_sha256=digest(target))
            if result.exists():
                with np.load(result, allow_pickle=False) as f:
                    m = json.loads(f["meta"].item())
                    if (m["identity"]["public_sha256"] != public_hash or m["identity"]["env"] != env or
                            m["identity"]["code"] != full_code_identity()):
                        raise ValueError(f"forecast identity mismatch for {env}")
                    means = {arm: levels_and_variance(f[arm], W) for arm in ARMS}
                    w = means["P"][1] * W_T[None, :, None, None]
                    risk = {arm: score(means[arm][0], truth, w) for arm in ARMS}
                    contrasts = {f"G{i+1}": {arm: risk[arm][i]["risk"]["Mix"] - risk["P"][i]["risk"]["Mix"]
                                              for arm in ARMS[1:]} for i in (1, 2)}
                    archive_same_w = score(archive_P, truth, w)
                    shifts = [a["risk"]["Mix"]-b["risk"]["Mix"] for a,b in zip(archive_same_w, risk["P"])]
                    node_diff = float(np.max(np.abs(z["archived_P_mix_nodes"] - f["P"][..., 0, :])))
                    stable = max(map(abs, shifts)) < 6.25e-5
                    row.update(status="PAIRED_ALL_ARMS" if stable else "ARCHIVE_P_PAIR_MISMATCH",
                               risk=risk, contrast=contrasts, forecast=m, archive_vs_paired_risk_shift=shifts,
                               archive_vs_paired_mix_node_maxabs=node_diff, historical_node_1e_8=node_diff <= 1e-8)
            outcomes[env] = row
    paired = {env: r for env, r in outcomes.items() if r["status"] == "PAIRED_ALL_ARMS"}
    description = None
    if len(paired) == 8:
        families = {f: {g: {arm: float(np.mean([r["contrast"][g][arm] for e, r in paired.items()
                                              if e.startswith(f"SRPD-{f}-")]))
                            for arm in ARMS[1:]} for g in ("G2", "G3")} for f in ("W1", "W2")}
        description = dict(by_family=families, equal_family={g: {arm: (families["W1"][g][arm]+families["W2"][g][arm])/2
                                                                   for arm in ARMS[1:]} for g in ("G2", "G3")})
    jwrite(args.out / "Q1_FOLLOWUP.json", dict(assignment_sha256=digest(args.inputs / "ASSIGNMENT.json"),
        cohort=plan["cohort"], paired_complete=len(paired), paired_summary=description, environments=outcomes))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    sub = cli.add_subparsers(dest="action", required=True)
    a = sub.add_parser("stage")
    a.add_argument("--package", type=Path, required=True)
    a.add_argument("--archives", type=Path, required=True)
    a.add_argument("--inventory", type=Path, required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--package", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--envs", nargs="+")
    f.add_argument("--theta", type=Path)
    f.add_argument("--dev-provenance", type=Path)
    f.add_argument("--support", type=Path)
    m = sub.add_parser("merge")
    m.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    {"stage": stage, "forecast": forecast, "merge": merge}[args.action](args)


if __name__ == "__main__":
    main()
