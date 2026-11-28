"""Machine verification of v3.5 SRI outputs: checkpoints, root registry, deterministic re-execution,
frame witnesses, learned-representation restoration, provenance source hashes."""
import json
from pathlib import Path
import sys
import tempfile

from common_sri import REPO, SPEC, STUDY, dump, sha
import numpy as np

RUNS = STUDY / "runs"
VALID = ["sriAuditGuard001", "sriScopedExp002", "sriScopedRep002", "sriScopedAudit001", "sriReprExp001", "sriReprRep001",
         "sriRecExp001", "sriRecRep001", "sriActiveExp001", "sriActiveRep001"]
STAGE_OF = {"sriAuditGuard001": "audit_guard", "sriScopedAudit001": "audit_guard", "sriScopedExp002": "exploration",
            "sriScopedRep002": "replication", "sriReprExp001": "exploration", "sriReprRep001": "replication",
            "sriRecExp001": "exploration", "sriRecRep001": "replication", "sriActiveExp001": "inquiry_exploration",
            "sriActiveRep001": "inquiry_replication"}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not ("cpu" in k.lower() or k in ("elapsed",))}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def main():
    out = {}
    # 1 checkpoints + 2 roots
    ck_ok = ck_n = 0
    bad_roots = []
    for run in VALID:
        d = RUNS / run
        if not d.exists():
            out.setdefault("missing_runs", []).append(run)
            continue
        a, b = SPEC["roots"][STAGE_OF[run]]
        for p in d.glob("*__*.json"):
            r = json.loads(p.read_bytes())
            if "checkpoint" in r:
                ck_n += 1
                ck_ok += sha((d / r["checkpoint"]["file"]).read_bytes()) == r["checkpoint"]["sha256"]
            root = r.get("root")
            if root is not None and not (a <= root <= b):
                bad_roots.append((run, root))
            for lo, hi in SPEC["roots"]["sealed"] + [SPEC["roots"]["reserved_confirmation_not_run"]]:
                if root is not None and lo <= root <= hi:
                    bad_roots.append((run, root, "SEALED"))
        if (d / "raw.json").exists():
            for r in json.loads((d / "raw.json").read_bytes()):
                if not (a <= r["root"] <= b):
                    bad_roots.append((run, r["root"]))
    out["checkpoints"] = {"files": ck_n, "sha_match": ck_ok}
    out["roots"] = {"outside_registered_or_sealed": bad_roots}
    # 3 deterministic re-execution (one unit per phase)
    import scoped_sri, repr_sri, recursive_sri, active_sri, audit_sri
    det = {}
    cases = [("B", scoped_sri.job, ("replication", "partial", 110201), "sriScopedRep002"),
             ("C", repr_sri.job, ("replication", "latent", 110201), "sriReprRep001"),
             ("D", recursive_sri.job, ("replication", "nonlinear", 110201), "sriRecRep001"),
             ("EF", active_sri.job, ("inquiry_replication", "activeClean", 110451), "sriActiveRep001")]
    for lab, fn, args, run in cases:
        src = RUNS / run / f"{args[1]}__{args[2]}.json"
        if not src.exists():
            det[lab] = "source missing"
            continue
        with tempfile.TemporaryDirectory() as t:
            fn(*args, Path(t))
            new = json.loads((Path(t) / src.name).read_bytes())
        old = json.loads(src.read_bytes())
        new.pop("checkpoint", None); old.pop("checkpoint", None)
        det[lab] = strip(new) == strip(old)
    a2 = audit_sri.a2_job.__wrapped__ if hasattr(audit_sri.a2_job, "__wrapped__") else None
    out["deterministic_reexecution"] = det
    # 5 frame witnesses (Phase B replication)
    from core_csi import Frame
    wit = wit_ok = 0
    for p in (RUNS / "sriScopedRep002").glob("*__*.json"):
        r = json.loads(p.read_bytes())
        with np.load(p.with_suffix(".npz")) as z:
            for arm in ("SRI1", "SRIK", "Guard"):
                for j, f in enumerate(r["arms"][arm]["frames"]):
                    wit += 1
                    fr = Frame(f["kind"], z[f"{arm}/frame{j}/basis"], int(f["key"].split("-")[0]), f["parent"])
                    wit_ok += fr.key == f["key"]
    out["frame_witnesses"] = {"frames": wit, "key_match": wit_ok}
    # 6 learned representation restoration (Phase C replication)
    from repr_sri import Rep, frame_for, predictor
    from world_sri import make
    from core_csi import mse
    rs = rs_ok = 0
    for p in sorted((RUNS / "sriReprRep001").glob("latent__*.json"))[:4]:
        r = json.loads(p.read_bytes())
        with np.load(p.with_suffix(".npz")) as z:
            rep = Rep(z["learned_W"], z["learned_b"], [0, 1, 2, 3, 4])
            basis = z["frame_learned"]
        fr = Frame("learned", basis, -1, None)
        w = make("latent", r["root"])
        tr, ty = w.panel(881 + 13, 13, 16)
        q, tq = w.panel(919 + 13, 13, 128, True)
        rs += 1
        rs_ok += abs(mse(predictor(rep, fr)(tr[:8], ty[:8], q), tq) - r["assay"][0]["shots"]["8"]["learned_dir"]["intervention"]) < 1e-12
    out["representation_restore"] = {"checked": rs, "exact": rs_ok}
    # 4 provenance source hashes versus current files
    prov = {}
    for run in VALID:
        pv = RUNS / run / "provenance.json"
        if pv.exists():
            h = json.loads(pv.read_bytes())["sha256"]
            prov[run] = [k for k, v in h.items() if (REPO / k).exists() and sha((REPO / k).read_bytes()) != v]
    out["provenance_changed_sources"] = prov
    dump(STUDY / "reports/verification.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
