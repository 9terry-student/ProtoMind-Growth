"""Read back observation boundaries, lineage and the predeclared exploratory endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import CASES, ENVIRONMENTS, EXTRA, LANES, WARM, digest, jwrite, tensor_digest


def readback(path):
    base = path / "history.npz"
    q = path / "queries.npz"
    world = path / "world.npz"
    evidence = path / "evaluator.npz"
    output = path / "forecast.npz"
    with (np.load(base, allow_pickle=False) as h, np.load(q, allow_pickle=False) as queries,
          np.load(world, allow_pickle=False) as w, np.load(evidence, allow_pickle=False) as y,
          np.load(output, allow_pickle=False) as o):
        m = json.loads(o["meta"].item())
        assert set(m["identity"]["inputs"]) == {"history.npz", "world.npz", "queries.npz"}
        assert m["identity"]["inputs"] == {p.name: digest(p) for p in (base, world, q)}
        assert np.array_equal(y["Y"][3], y["Y"][4])
        assert np.array_equal(y["active_shift"][3], y["active_shift"][4])
        assert np.array_equal(y["pre_world"][4], y["present_world"][4])
        assert np.array_equal(y["old_mode_compensation"][4], y["present_world"][4])
        assert not np.array_equal(y["pre_world"][3], y["present_world"][3])
        assert np.all(queries["Q"][..., -1, 1:] == 0)
        fixed_parent = {k: tensor_digest(h[k]) for k in h.files if k.startswith("g1__P__in__")}
        prior_bundle = {k: tensor_digest(h[k]) for k in h.files if k.startswith("g1__t24__P__")}
        assert len(fixed_parent) == 9 and len(prior_bundle) >= 16
        tape, delta, tape_base = w["tape"], w["world_shift"], w["tape_base"]
        histories = {}
        for i, case in enumerate(CASES):
            seen = o[f"{case}__seen_obs"]
            ids = [tuple(map(int, row)) for row in o[f"{case}__seen_id"]]
            expected = np.stack([tape[j] for j in ids])
            expected[:, -1, 2] += np.array([delta[i, lane, mode] for lane, mode, _ in ids])
            assert np.array_equal(seen, expected) and len(set(ids)) == WARM * len(LANES) + EXTRA
            a = o[f"{case}__deployed_calibration"]
            b = o[f"{case}__updated_calibration"]
            changed = o[f"{case}__active__24__revised"]
            preds = o[f"{case}__seen_pred"]
            assert np.array_equal(preds, np.array([tape_base[j] + a[j[:2]] for j in ids]))
            assert np.array_equal(a[~changed], b[~changed])
            assert np.array_equal(o["KEEP"][i][~changed], o["active"][i, -1][~changed])
            assert len(m["acquisitions"][case + ".round_robin"]) == len(ids)
            histories[case] = dict(observed_transitions=len(ids)*seen.shape[-2], observed_episodes=len(ids),
                support_sha256=tensor_digest(seen), chronological_ids_sha256=tensor_digest(np.array(ids)),
                deployment_revision_sha256=tensor_digest(a), local_revision_sha256=tensor_digest(b),
                local_revised_lane_modes=np.argwhere(changed).tolist(),
                reset_bundle_prefix="U_W" if case == "U_M" else case)
    return dict(history_sha256=digest(base), prior_support_sha256=tensor_digest_from(base, "S"),
                incoming_parent=fixed_parent, G2_operating_bundle=prior_bundle, revisions=histories)


def tensor_digest_from(path, key):
    with np.load(path, allow_pickle=False) as z:
        return tensor_digest(z[key])


def disposition(records):
    wm = [(r, case) for r in records for case in ("W", "M")]
    recovered = stable_bad = stable_total = missed = changed = correct = passive = acquired = 0
    for r, case in wm:
        cell = r["holdout"][case]
        local, keep = (cell["arms"][k] for k in ("LOCAL", "KEEP"))
        recovered += local["target_risk"] < keep["target_risk"]
        stable_bad += local["stable_mode_revisions"]
        stable_total += local["stable_modes"]
        missed += local["missed_changed_modes"]
        changed += local["changed_modes"]
        correct += cell["acquisition"]["active"]["evaluator_attribution"] == case
        passive += cell["acquisition"]["round_robin"]["evaluator_attribution"] == case
        acquired += local["target_risk"] < cell["arms"]["LOCAL_ROUND_ROBIN"]["target_risk"]
    u = [r["holdout"]["U_W"]["acquisition"]["active"]["evaluator_attribution"] for r in records]
    overconfident = sum(x != "DEFER" for x in u)
    totals = {}
    for phase in ("prepare", "forecast", "scoring"):
        totals[phase] = {f: sum(c[f] for r in records for c in r[phase].values()) for f in ("cpu_s", "wall_s")}
    return dict(WM_target_risk_better=recovered, WM_cells=len(wm), stable_mode_revisions=stable_bad,
                stable_modes=stable_total, WM_missed_modes=missed, WM_changed_modes=changed,
                active_WM_correct=correct, round_robin_WM_correct=passive, active_target_risk_better_than_round_robin=acquired,
                U_overconfident=overconfident, U_pairs=len(u), costs=totals,
                registered_DEVELOPMENT_CRITERIA=bool(recovered >= 6 and stable_bad / stable_total <= .05 and overconfident == 0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    args = cli.parse_args()
    records = json.loads((args.raw / "RESULTS.json").read_text())["records"]
    evidence = {env: readback(args.raw / env) for env in ENVIRONMENTS}
    jwrite(args.raw / "READBACK_AND_DISPOSITION.json", dict(lineage=evidence, metrics=disposition(records)))
