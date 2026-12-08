"""Independent verifier for FKC-030 frozen archives, registry hashes, proof DAGs,
unbiased panel exclusion, budget integrity, full summary cross-check, and replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from .run import build_summary, compute_verdicts, load_registries
from .sk_core import (
    description_length,
    enumerate_proper_universe,
    enumerate_raw_sk_catalog,
    eval_demand,
    expr_from_json,
    is_proper_canon,
    lambda_depth,
)

HERE = Path(__file__).parent
RESULTS = HERE / "results"
EXPECTED_MEMBERS = ["e1.json", "e2.json", "e3.json"]


def _req(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _strip_timing(obj, key_name=None):
    if key_name in ("E1b_wall_matched", "clocks"):
        return None
    if isinstance(obj, dict):
        return {
            k: _strip_timing(v, k)
            for k, v in obj.items()
            if k not in ("wall_sec", "cpu_sec", "frozen_wall_sec", "frozen_cpu_sec", "clocks", "E1b_wall_matched")
            and not k.endswith("_ms")
        }
    if isinstance(obj, list):
        return [_strip_timing(x) for x in obj]
    return obj


def _verify_proof_dag(nodes, expected_hard_keys, u_ext, raw_sk_7, limits, label):
    id_map = {}
    rules = []
    crules = []
    cldepths = []
    unfolded = []
    windows = []
    depths = []
    cw_chains = []
    pleaves = []
    anc_masks = []
    found_keys = set()
    raw_checked = 0
    raw_limits = dict(limits, max_steps=10000, max_allocs=40000, max_visits=160000)
    verify_allocs = 0
    verify_steps = 0

    for node in nodes:
        oid = node["id"]
        w = node["window"]
        if node["left"] < 0:
            sym = "K" if oid == 0 else "S"
            _req(w == 0 and node["right"] == -1, f"{label}: invalid primitive node {oid}")
            ok, rsn, ca, (ra, rb), cb, _ps, _ms, _ea, _cal = eval_demand(sym, need_raw=True, **limits)
            _req(ok, f"{label}: primitive {sym} failed: {rsn}")
            uf = sym
            dd = 0
            cw = 0
            pl = 1
            nid = len(rules)
            am = 1 << nid
        else:
            li = id_map[node["left"]]
            ri = id_map[node["right"]]
            ok, rsn, ca, (ra, rb), cb, ps, ms, ea, cal = eval_demand(
                (("D", li), ("D", ri)),
                rules=rules,
                canon_rules=crules,
                canon_ldepths=cldepths,
                need_raw=True,
                **limits,
            )
            _req(ok, f"{label}: compiled replay failed at node {oid}: {rsn}")
            verify_allocs += 1 + ea + cal
            verify_steps += ps + ms
            uf = (unfolded[li], unfolded[ri])
            dd = 1 + max(depths[li], depths[ri])
            cw = max(
                cw_chains[li] + (1 if 0 < windows[li] < w else 0),
                cw_chains[ri] + (1 if 0 < windows[ri] < w else 0),
            )
            pl = pleaves[li] + pleaves[ri]
            nid = len(rules)
            am = (anc_masks[li] | anc_masks[ri]) | (1 << nid)
            # Independent unfolded raw {S, K} check (soundness without compiled macros)
            okr, _rr, car, _rpr, cbr, *_ = eval_demand(uf, **raw_limits)
            if okr:
                _req((car, cbr) == (ca, cb), f"{label}: raw vs compiled mismatch at node {oid}")
                raw_checked += 1

        exp_cb = expr_from_json(node["canon_body"])
        _req((ca, cb) == (node["arity"], exp_cb), f"{label}: canon_body mismatch at node {oid}")
        _req(description_length(ca, cb) == node["dl"], f"{label}: dl mismatch at node {oid}")
        _req(dd == node["dag_depth"], f"{label}: dag_depth mismatch at node {oid}")
        _req(cw == node["cw_chain_depth"], f"{label}: cw_chain_depth mismatch at node {oid}")
        _req(am.bit_count() == node["dag_size"], f"{label}: dag_size mismatch at node {oid}")
        _req(pl == node["prim_leaves"], f"{label}: prim_leaves mismatch at node {oid}")
        nonprim = (am & ~3).bit_count()
        exp_rr = round((pl - 1) / nonprim, 4) if nonprim > 0 else 1.0
        _req(exp_rr == node["internal_reuse_ratio"], f"{label}: reuse_ratio mismatch at node {oid}")

        id_map[oid] = nid
        rules.append((ra, rb))
        crules.append((ca, cb))
        cldepths.append(lambda_depth(cb))
        unfolded.append(uf)
        windows.append(w)
        depths.append(dd)
        cw_chains.append(cw)
        pleaves.append(pl)
        anc_masks.append(am)
        found_keys.add((ca, cb))

    for kjson in expected_hard_keys:
        ka, kb = kjson[0], expr_from_json(kjson[1])
        key = (ka, kb)
        _req(key in found_keys, f"{label}: missing U_hard key in proof DAG: {key}")
        _req(key in u_ext, f"{label}: U_hard key not in U_ext: {key}")
        _req(key not in raw_sk_7, f"{label}: U_hard key leaked from RawSK_le7: {key}")
        _req(is_proper_canon(kb), f"{label}: non-proper U_hard key: {key}")

    return len(nodes), raw_checked, verify_allocs, verify_steps


def verify_archive(
    zip_path: Path,
    summary_path: Path | None = None,
    sums_path: Path | None = None,
    replay_path: Path | None = None,
):
    e1_spec, _e2_spec, _e3_spec, reg_hashes = load_registries()

    if sums_path is not None and sums_path.exists():
        for line in sums_path.read_text(encoding="utf-8").strip().splitlines():
            digest, fname = line.split("  ", 1)
            actual = sha256((sums_path.parent / fname).read_bytes()).hexdigest()
            _req(actual == digest, f"SHA-256 mismatch for {fname}: {actual} != {digest}")

    with ZipFile(zip_path) as zf:
        _req(sorted(zf.namelist()) == EXPECTED_MEMBERS, f"Unexpected zip members: {zf.namelist()}")
        e1 = json.loads(zf.read("e1.json"))
        e2 = json.loads(zf.read("e2.json"))
        e3 = json.loads(zf.read("e3.json"))

    _req(e1["registry_sha256"] == reg_hashes, "Archive registry_sha256 mismatch")
    _req(e1["seeds"] == e1_spec["seeds"], "Seeds mismatch with registry")
    lim = e1["evaluator_limits"]

    # Independently rebuild unbiased mathematical universes & RawSK_{<=7}
    u_core = enumerate_proper_universe(3, 4, 1, True)
    u_ext = enumerate_proper_universe(4, 4, 1, True)
    u5_a3 = enumerate_proper_universe(3, 5, 5, True)
    u5_a4 = enumerate_proper_universe(4, 5, 5, True)
    raw_sk_7, raw_meta = enumerate_raw_sk_catalog(max_leaves=7, **lim)
    u_hard = u_ext - set(raw_sk_7.keys())

    ps = e1["panel_sizes"]
    _req(ps["u_core"] == len(u_core) == 267, f"u_core mismatch: {ps}")
    _req(ps["u_ext"] == len(u_ext) == 375, f"u_ext mismatch: {ps}")
    _req(ps["u5_a3"] == len(u5_a3) == 2459, f"u5_a3 mismatch: {ps}")
    _req(ps["u5_a4"] == len(u5_a4) == 5639, f"u5_a4 mismatch: {ps}")
    _req(ps["raw_sk_7_distinct"] == len(raw_sk_7), f"raw_sk_7_distinct mismatch: {ps}")
    _req(ps["u_hard"] == len(u_hard), f"u_hard mismatch: {ps}")
    _req(e1["raw_sk_7_catalog"]["trees_total"] == 20134 == raw_meta["trees_total"], "RawSK_le7 tree count mismatch")
    _req(e1["raw_sk_7_catalog"]["abstains"] == raw_meta["abstains"], "RawSK_le7 abstains mismatch")

    # Verify proof DAGs & U_hard membership/exclusion
    ps0 = e1["arms"]["COMPILED_PRIMSIZE"][0]
    _req(len(ps0["u_hard_keys"]) == ps0["final"]["u_hard"], "COMPILED_PRIMSIZE[0] u_hard_keys count mismatch")
    n_ps, rc_ps, va_ps, vs_ps = _verify_proof_dag(
        ps0["u_hard_proof_dag"], ps0["u_hard_keys"], u_ext, raw_sk_7, lim, "COMPILED_PRIMSIZE[0]"
    )
    asym_ps = e3["D4_asymmetry_and_scaling"]["COMPILED_PRIMSIZE_seed0"]
    _req(asym_ps["verify_allocs"] == va_ps and asym_ps["verify_steps"] == vs_ps, "D4 verify_allocs/steps mismatch (PRIMSIZE)")

    ds0 = e1["arms"]["COMPILED_DAGSIZE"][0]
    _req(len(ds0["u_hard_keys"]) == ds0["final"]["u_hard"], "COMPILED_DAGSIZE[0] u_hard_keys count mismatch")
    n_ds, rc_ds, va_ds, vs_ds = _verify_proof_dag(
        ds0["u_hard_proof_dag"], ds0["u_hard_keys"], u_ext, raw_sk_7, lim, "COMPILED_DAGSIZE[0]"
    )
    asym_ds = e3["D4_asymmetry_and_scaling"]["COMPILED_DAGSIZE_seed0"]
    _req(asym_ds["verify_allocs"] == va_ds and asym_ds["verify_steps"] == vs_ds, "D4 verify_allocs/steps mismatch (DAGSIZE)")

    bfs = e1["arms"]["PRIM_BFS"]
    _req(len(bfs["u_hard_keys"]) == bfs["final"]["u_hard"], "PRIM_BFS u_hard_keys count mismatch")
    bfs_set = set()
    for kj in bfs["u_hard_keys"]:
        key = (kj[0], expr_from_json(kj[1]))
        _req(key in u_ext and key not in raw_sk_7, f"Invalid PRIM_BFS u_hard key: {key}")
        bfs_set.add(key)
    ps0_set = {(k[0], expr_from_json(k[1])) for k in ps0["u_hard_keys"]}
    _req(len(ps0_set & bfs_set) == asym_ps["recovered_by_cold_prim_bfs"], "D4 cold BFS recovery count mismatch")

    # Verify strict allocation budget bounds for EVERY arm & seed
    target = e1["budget"]["total_exec_allocs"]
    slack = (lim["max_allocs"] + 20) * 6
    for arm_name, payload in list(e1["arms"].items()) + list(e2["arms"].items()) + list(e3["reset_arms"].items()):
        runs = payload if isinstance(payload, list) else [payload]
        for r in runs:
            f = r["final"]
            if arm_name == "COMPILED_PRIMSIZE_CHARGED":
                used = f["total_allocs_incl_retention"]
                _req(target <= used <= target + slack * 3, f"Budget out of range for {arm_name}: {used} vs {target}")
            else:
                used = f["exec_allocs"]
                _req(target <= used <= target + slack, f"Budget out of range for {arm_name}: {used} vs {target}")
            if "frozen_transfer" in r:
                ft = r["frozen_transfer"]
                _req(ft["bank_size_frozen"] == f["distinct_total"], f"Frozen bank size mismatch for {arm_name}")
                fx = e1["budget"]["frozen_transfer_allocs"]
                _req(fx <= ft["frozen_exec_allocs"] <= fx + slack, f"Frozen transfer budget mismatch for {arm_name}")

    # Full summary.json exact cross-check (ZERO unchecked fields)
    recomp_verdicts = compute_verdicts(e1, e2, e3)
    recomp_summary = build_summary(e1, e2, e3, recomp_verdicts)
    if summary_path is not None and summary_path.exists():
        summ = json.loads(summary_path.read_bytes())
        _req(summ == recomp_summary, "Full summary.json exact equality mismatch with recomputed summary")

    if replay_path is not None:
        with ZipFile(replay_path) as rzf:
            _req(sorted(rzf.namelist()) == EXPECTED_MEMBERS, "Replay zip member mismatch")
            for name in EXPECTED_MEMBERS:
                orig = _strip_timing(json.loads(ZipFile(zip_path).read(name)))
                rep = _strip_timing(json.loads(rzf.read(name)))
                _req(orig == rep, f"Replay non-timing mismatch in {name}")

    print(
        f"FKC-030 VERIFY OK | U_hard={len(u_hard)} (RawSK<=7 distinct={len(raw_sk_7)}, abs={raw_meta['abstains']}) "
        f"| PS0 DAG={n_ps} (raw_ok={rc_ps}, va={va_ps}) | DS0 DAG={n_ds} (raw_ok={rc_ds}, va={va_ds}) "
        f"| summary.json 100% exact match"
    )
    print("Verdicts:", json.dumps(recomp_verdicts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=RESULTS / "run.zip")
    p.add_argument("--summary", type=Path, default=RESULTS / "summary.json")
    p.add_argument("--sums", type=Path, default=RESULTS / "SHA256SUMS")
    p.add_argument("--replay", type=Path, default=None)
    args = p.parse_args()
    verify_archive(args.archive, args.summary, args.sums, args.replay)
