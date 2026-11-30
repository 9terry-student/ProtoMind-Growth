"""R006 Q2 observed-development runner. Prepare, predict and evaluate are separate commands."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from contextlib import contextmanager
from zipfile import ZipFile

import numpy as np

ROOTS = (276001, 276002)
FAMILIES = ("W1", "W2")
MODEL_ROOT = 276001
ENVIRONMENTS = tuple(f"{f}_{r}" for f in FAMILIES for r in ROOTS)
ARMS = ("P", "R", "Xsame", "Xcross", "C", "D")
CHECKS = ("restore", "gauge")
HEADS = ("Mix", "K1", "K2")
STEPS = (4, 8, 12, 16, 24)
W_T = np.array((.1, .2, .2, .3, .2))
UPDATE = tuple(range(16))
TEST = tuple(range(24, 32))
PROBES = UPDATE + TEST
TOL = 1e-12


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tensor_digest(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def atomically(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def jwrite(path, value):
    atomically(path, lambda f: f.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"))


def npwrite(path, arrays, meta):
    atomically(path, lambda f: np.savez_compressed(f, **arrays, meta=np.array(json.dumps(meta, allow_nan=False))))


@contextmanager
def meter(log, label):
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        yield
    finally:
        log[label] = dict(cpu_s=time.process_time() - cpu, wall_s=time.perf_counter() - wall)


def configure(package):
    package = Path(package).resolve()
    dep = package / "deps"
    paths = dict(SRC="src", A3="srcA3", FMCODE="fmcode", LVL="r006lvl_pkg",
                 NSKE="nske", NSKE3="nske3", NSKE31="r4", ONLINE2="online2")
    for key, folder in paths.items():
        os.environ[f"SRPD_{key}"] = str(dep / folder)
    for key in ("SRC", "A3", "FMCODE", "LVL"):
        os.environ[f"R006_{key}"] = os.environ[f"SRPD_{key}"]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(package / "srpd"))
    import srpd_common

    return srpd_common


def archive_names(f, root):
    return f"eval_data/{f}_{root}.pt", f"jobs/{f}_{MODEL_ROOT}_Rev4_LCEBOF/w80_theta.pt"


def prepare(args):
    """Trusted input extraction. It writes only public S, masked Q and law signs for assignment."""
    import torch
    from pm_astra_next import worlds
    from r4_live import support

    with ZipFile(args.archive) as archive:
        for f in FAMILIES:
            _, theta_member = archive_names(f, MODEL_ROOT)
            theta = archive.read(theta_member)
            atomically(args.inputs / f"{f}_theta.pt", lambda handle: handle.write(theta))
            for root in ROOTS:
                member, _ = archive_names(f, root)
                raw = archive.read(member)
                data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
                S = data["S"].numpy()
                support_replay_maxabs = float(np.max(np.abs(S - support(f, root))))
                if support_replay_maxabs > TOL:
                    raise ValueError("archived support diverges from the frozen generator")
                Q = data["Q"][:, :, list(PROBES)].clone().numpy()
                Q[..., -1, 1:] = 0.
                law = [worlds.law(f, root, 900000 + i, 1 if i < 8 else -1) for i in range(16)]
                signs = np.sign([[x["s"], x["s2"], x["c"]] for x in law]).astype(np.int8)
                npwrite(args.inputs / f"{f}_{root}.npz", dict(S=S, Q=Q, signs=signs),
                        dict(archive_member=member, archive_member_sha256=hashlib.sha256(raw).hexdigest(),
                             probe_ids=PROBES, support_replay_maxabs=support_replay_maxabs))


def donor_lanes(recipient, donor, parent_g, crossed):
    """Match the parent's active sign and minimise mismatch on the other declared law signs."""
    lanes = []
    for i, signs in enumerate(recipient):
        expected = -signs[parent_g] if crossed else signs[parent_g]
        matches = np.flatnonzero(donor[:, parent_g] == expected)
        if len(matches) == 0:
            raise ValueError("no donor lane with designated sign")
        other = [j for j in range(signs.size) if j != parent_g]
        lanes.append(int(min(matches, key=lambda j: (np.count_nonzero(donor[j, other] != signs[other]), j != i, j))))
    return lanes


def parent_slice(u, parent, lanes):
    return u.Parents({k: v[lanes].clone() for k, v in parent.k1.items()},
                     parent.k2_w[lanes].clone(), parent.k2_rms[lanes].clone())


def direct_support(support, g, T):
    import torch

    parts = [support[i] for i in range(g)] + [support[g, :, :T]]
    return torch.cat(parts, dim=1) if g else parts[0]


def experience(support, direct, family, root, g, T):
    """Identity independent of byte content. IDs retain episode boundaries even for the direct fit."""
    from collections import Counter

    blocks = [24] * g + [T]
    ids = [[family, root, i, 900000 + lane, t] for lane in range(len(direct))
           for i, n in enumerate(blocks) for t in range(n)]
    counts = Counter(map(tuple, ids))
    cursor = 0
    for i, n in enumerate(blocks):
        np.testing.assert_array_equal(direct[:, cursor:cursor + n], support[i, :, :n])
        cursor += n
    if cursor != direct.shape[1]:
        raise ValueError("direct support contains extra rows")
    return dict(block_len=blocks, unique=len(counts), exposures=len(ids),
                repeats=len(ids) - len(counts), row_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                content_order_sha256=tensor_digest(direct), per_lane=len(ids) // len(direct))


def put_parent(arrays, key, parent):
    if parent is None:
        return
    arrays.update({f"{key}__{k}": v.numpy() for k, v in parent.k1.items()})
    arrays[f"{key}__k2_w"] = parent.k2_w.numpy()
    arrays[f"{key}__k2_rms"] = parent.k2_rms.numpy()


def put_bundle(arrays, key, bundle, diagnostics):
    put_parent(arrays, key + "__out", bundle.parent)
    for k in ("k2_state", "k2_operator", "k2_var", "log_weights", "log_weights2"):
        arrays[f"{key}__{k}"] = getattr(bundle, k).numpy()
    for k in ("start", "promoted", "model_scores", "k2_virtual_mse"):
        arrays[f"{key}__{k}"] = diagnostics[k].numpy()
    for k, v in diagnostics["k1"].items():
        arrays[f"{key}__k1_{k}"] = v.numpy()


def node_levels(model, u, ev, b, Q, nodes):
    from r006lvl.levels import levels_parts

    return np.stack([np.stack([x.numpy() for x in levels_parts(
        model, u, ev, b, Q, action[None, :].expand(len(Q), -1).contiguous())], axis=-1)
        for action in nodes.unbind(1)], axis=-1)


def operational_content(model, u, parent, support):
    import torch

    # Fixed recipient probe of the internal parent function, with no world or evaluator.
    h = u.encode(model.k1.gru, support)[:, :8].repeat_interleave(16, 1)
    a = torch.linspace(-1., 1., 16, dtype=h.dtype).repeat(8).expand(len(h), -1)
    p = parent.k1
    coeff = p["w_inline"] / p["s_rms"][:, None]
    uv = (model.k1.psi3(h, a, p["dw_c"], p["db_c"]) * coeff[:, None]).sum(-1)
    K1 = torch.stack((uv, uv.square(), uv * a), -1)
    K2 = u.canonical(parent.k2_w, parent.k2_rms)
    return K1.numpy(), K2.numpy()


def adapt_one(model, support, par, calls, label):
    with meter(calls, label):
        return model.adapt(support, par)


def read_input(folder, f, r):
    with np.load(folder / f"{f}_{r}.npz", allow_pickle=False) as z:
        if set(z.files) != {"S", "Q", "signs", "meta"}:
            raise ValueError("model fixture contains an unexpected field")
        S, Q, signs = (z[key] for key in ("S", "Q", "signs"))
        if S.shape != (3, 16, 24, 3) or Q.shape != (3, 16, len(PROBES), 5, 3):
            raise ValueError("unexpected model fixture shape")
        if S.dtype != np.float64 or Q.dtype != np.float64 or np.any(Q[..., -1, 1:] != 0.):
            raise ValueError("forecast inputs must be float64 with masked final rows")
        if tuple(json.loads(z["meta"].item())["probe_ids"]) != PROBES:
            raise ValueError("probe identities differ from the contract")
        return S, Q, signs


def predict_environment(args, f, root, code_id, src_id):
    import torch
    import unified as u
    import eval_r41 as ev
    from stage0a.common import probe_node_grid

    full = args.profile == "full"
    donor_root = ROOTS[1 - ROOTS.index(root)]
    theta = args.inputs / f"{f}_theta.pt"
    identity = dict(contract=code_id, frozen_files_sha256=src_id, profile=args.profile, family=f, root=root,
                    model_root=MODEL_ROOT, theta_sha256=digest(theta),
                    input_sha256=digest(args.inputs / f"{f}_{root}.npz"),
                    donor_input_sha256=digest(args.inputs / f"{f}_{donor_root}.npz") if full else None)
    path = args.out / f"{f}_{root}.forecast.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            meta = json.loads(existing["meta"].item())
            if meta["identity"] != identity or not np.isfinite(existing["P_levels"]).all():
                raise ValueError(f"cannot resume incompatible result {path}")
        return False

    calls, arrays, rows, donor_map, control = {}, {}, {}, {}, {}
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    with meter(calls, "load"):
        S_np, Q_np, signs = read_input(args.inputs, f, root)
        S, Q = torch.from_numpy(S_np), torch.from_numpy(Q_np)
        model = u.make(u.R4).eval().requires_grad_(False)
        model.load_state_dict(torch.load(theta, weights_only=True, map_location="cpu"))
        theta_before = {k: tensor_digest(v.numpy()) for k, v in model.state_dict().items()}
        nodes, weights = probe_node_grid(32, 32)
        nodes = torch.from_numpy(nodes[list(PROBES)])
        arrays.update(S=S_np, Q=Q_np, signs=signs, probe_ids=np.array(PROBES), weights=weights[list(PROBES)])
        if full:
            DS_np, _, donor_signs = read_input(args.inputs, f, donor_root)
            DS = torch.from_numpy(DS_np)
            arrays.update(donor_S=DS_np, donor_signs=donor_signs)
    arm_names = ARMS if full else ("P",)
    shape = (3, len(STEPS), 16, len(PROBES), len(HEADS), 32)
    for arm in arm_names:
        arrays[f"{arm}_levels"] = np.empty(shape)
    if full:
        for check in CHECKS:
            arrays[f"{check}_levels"] = np.empty((2, *shape[2:]))

    with torch.no_grad():
        if full:
            donor = None
            donor_parents = []
            for dg in range(2):
                b, d = adapt_one(model, DS[dg], donor, calls, f"donor.G{dg + 1}.adapt")
                donor = b.parent
                put_bundle(arrays, f"donor__g{dg}", b, d)
                donor_parents.append(donor)
        p = None
        for g in range(3):
            parents = {"P": p}
            if g and full:
                parents.update(R=None, D=None)
                for arm, crossed in (("Xsame", False), ("Xcross", True)):
                    lanes = donor_lanes(signs, donor_signs, g - 1, crossed)
                    donor_map[f"G{g + 1}.{arm}"] = lanes
                    parents[arm] = parent_slice(u, donor_parents[g - 1], lanes)
                with meter(calls, f"G{g + 1}.corrupt"):
                    _, parents["C"], info = ev.make_shams(model, p, S[g - 1])
                for branch, fields in info.items():
                    for field, value in fields.items():
                        arrays[f"g{g}__C__{branch}_{field}"] = value.numpy()
                for arm, par in parents.items():
                    put_parent(arrays, f"g{g}__{arm}__in", par)
                    if par is not None:
                        K1, K2 = operational_content(model, u, par, S[g])
                        arrays[f"g{g}__{arm}__K1_content"] = K1
                        arrays[f"g{g}__{arm}__K2_content"] = K2
            for ti, T in enumerate(STEPS):
                sp = S[g, :, :T]
                direct = direct_support(S, g, T)
                cell = f"G{g + 1}.T{T}"
                rec = experience(S_np, direct.numpy(), f, root, g, T)
                rows[cell] = dict(P_lineage=rec, D_lineage=rec if full else None,
                                  current_rows=int(sp.shape[0] * T),
                                  foreign_parent_rows=16 * 24 * g if full and g else 0)
                for arm, par in parents.items():
                    key = f"{cell}.{arm}"
                    b, d = adapt_one(model, direct if arm == "D" else sp, par, calls, key + ".adapt")
                    put_bundle(arrays, f"g{g}__t{T}__{arm}", b, d)
                    with meter(calls, key + ".nodes"):
                        lv = node_levels(model, u, ev, b, Q[g], nodes)
                    arrays[f"{arm}_levels"][g, ti] = lv
                    if arm == "P":
                        next_parent = b.parent
                        if T == 24 and g > 0 and full:
                            with meter(calls, key + ".leakage"):
                                poison = Q[g].clone()
                                poison[..., -1, 1] = -.73
                                poison[..., -1, 2] = 17.
                                control[f"G{g + 1}.future_mutation_maxabs"] = float(
                                    np.max(np.abs(node_levels(model, u, ev, b, poison, nodes) - lv)))
                if not g and full:
                    for arm in ARMS[1:]:
                        arrays[f"{arm}_levels"][g, ti] = arrays["P_levels"][g, ti]
                if full and g and T == 24:
                    for check, par in (("restore", ev.copy_p(p)), ("gauge", ev.scale_p(p, -2.5))):
                        key = f"{cell}.{check}"
                        b, d = adapt_one(model, sp, par, calls, key + ".adapt")
                        put_bundle(arrays, f"g{g}__t{T}__{check}", b, d)
                        with meter(calls, key + ".nodes"):
                            arrays[f"{check}_levels"][g - 1] = node_levels(model, u, ev, b, Q[g], nodes)
            p = next_parent
    if theta_before != {k: tensor_digest(v.numpy()) for k, v in model.state_dict().items()}:
        raise ValueError("frozen parameters changed")
    if any(not np.isfinite(arrays[f"{arm}_levels"]).all() for arm in arm_names):
        raise ValueError("nonfinite forecasts")
    meta = dict(identity=identity, optimizer_steps=0, runtime=dict(platform=platform.platform(), python=sys.version,
                torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                cpu=platform.processor(), mkldnn=torch.backends.mkldnn.is_available()), calls=calls,
                lineage=rows, donor_lanes=donor_map, controls=control,
                forecast_prewrite=dict(cpu_s=time.process_time() - cpu_start, wall_s=time.perf_counter() - wall_start))
    save_start = (time.process_time(), time.perf_counter())
    npwrite(path, arrays, meta)
    jwrite(args.out / f"{f}_{root}.forecast-write.json", dict(
        cpu_s=time.process_time() - save_start[0], wall_s=time.perf_counter() - save_start[1], bytes=path.stat().st_size))
    return True


def predict(args, common):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    src = Path(common.PATHS["SRC"])
    files = [src / item for item in ("unified.py", "stable_k1.py", "eval_r41.py", "pm_astra_next/rev3.py",
                                    "pm_astra_next/core.py")]
    files.extend((Path(common.PATHS["LVL"]) / "r006lvl/levels.py",
                  Path(common.PATHS["A3"]) / "stage0a/common.py"))
    src_id = {p.name: digest(p) for p in files}
    code_id = {"engine": digest(__file__), "contract": digest(Path(__file__).with_name(
        "PM_ASTRA_R006_Q2_RESEARCH_CONTRACT_KO.md"))}
    completed = 0
    for env in args.envs:
        f, root = env.split("_")
        written = predict_environment(args, f, int(root), code_id, src_id)
        print(f"{env} {'committed' if written else 'verified and skipped'}", flush=True)
        completed += int(written)
        if args.stop_after == completed:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--archive", type=Path, required=True)
    a.add_argument("--inputs", type=Path, required=True)
    for name in ("predict", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--envs", choices=ENVIRONMENTS, nargs="+", default=ENVIRONMENTS)
    p = sub.choices["predict"]
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--profile", choices=("full", "p"), default="full")
    p.add_argument("--stop-after", type=int)
    e = sub.choices["evaluate"]
    e.add_argument("--archive", type=Path, required=True)
    e.add_argument("--reference", type=Path)
    args = parser.parse_args()
    common = configure(args.package)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "predict":
        predict(args, common)
    else:
        from q2_evaluate import evaluate

        evaluate(args)


if __name__ == "__main__":
    main()
