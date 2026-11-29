"""Read-only audit of archived v3.9 transcripts. No v3.9 world is instantiated."""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "omega_v39_edi_neon" / "src"))
from core_edi import Core, phi

PROBLEMS = ("recurrence", "variantCommon", "variantRare", "decoy", "noRelated", "outOfScope",
            "twinWrong", "decoyPerm", "unidentifiable")


def audit_file(metadata, raw_binary):
    assert hashlib.sha256(raw_binary).hexdigest() == metadata["checkpoint"]["sha256"]
    result = {}
    with np.load(io.BytesIO(raw_binary), allow_pickle=False) as archive:
        for name in PROBLEMS:
            case = metadata["problems"][name]
            acts = tuple(case["interface"])
            bank = [archive[f"{name}/bank{i}"] for i in range(len(case["bank_ids"]))]
            core = Core([None, *bank], acts, (metadata["root"], "archive-audit"))
            trajectory = archive[f"{name}/EDI4_rows"]
            info = archive[f"{name}/Info4_rows"]
            overlap, same, spread, before = [], [], [], []
            for n, (t, a, s1, s2, y, asked) in enumerate(trajectory[:20]):
                if n >= 16:
                    beliefs = core.epistemic()
                    sc = np.array([phi(ai, (s1, s2)) for ai in acts])
                    ax = sc @ beliefs["Ainv"]
                    q = np.sum(sc * ax, axis=1)
                    info_top = int(np.argmax(q))
                    edi_top = int(np.argmax(core.edi_scores(sc, beliefs)))
                    overlap.append(a == info[n, 1])
                    same.append(info_top == edi_top)
                    variance_gain = beliefs["s2"] * np.mean((beliefs["U"] @ ax.T) ** 2, axis=0) / (1 + q)
                    total_gain = core.edi_scores(sc, beliefs)
                    spread.append(float(variance_gain[edi_top] / max(1e-12, total_gain[edi_top])))
                    before.append(bool(acts[edi_top] == a))
                core.observe(int(t), int(a), (float(s1), float(s2)), float(y), bool(asked))
            posterior = core.epistemic()
            probe = core.probe_select()
            result[name] = {"info_same_action_fraction": float(np.mean(overlap)),
                            "same_prefix_info_edi_argmax": float(np.mean(same)),
                            "variance_fraction": float(np.mean(spread)),
                            "edi_policy_replayed": all(before),
                            "likelihood_probe_agree": bool(posterior["lead"] == probe),
                            "likelihood_role": case["roles"][posterior["lead"]],
                            "probe_role": case["roles"][probe],
                            "max_weight": float(posterior["pi"].max()),
                            "weights": posterior["pi"].tolist()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = time.process_time_ns()
    with zipfile.ZipFile(args.archive) as z:
        ids = sorted(n for n in z.namelist() if "/ediBatRep001/root_" in n and n.endswith(".json"))
        result = {}
        for file in ids:
            metadata = json.loads(z.read(file))
            result[metadata["root"]] = audit_file(metadata, z.read(file[:-5] + ".npz"))
    summary = {}
    for problem in PROBLEMS:
        metrics = [r[problem] for r in result.values()]
        summary[problem] = {k: float(np.mean([r[k] for r in metrics])) for k in
                            ("info_same_action_fraction", "same_prefix_info_edi_argmax", "variance_fraction",
                             "edi_policy_replayed", "likelihood_probe_agree", "max_weight")}
    with args.output.open("x", encoding="utf8") as f:
        json.dump({"id": "dkiAuditV39-001", "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                   "old_roots_read_only": len(ids), "archival_cpu_ns": time.process_time_ns() - start,
                   "summary": summary, "roots": result}, f, indent=2)


if __name__ == "__main__":
    main()
