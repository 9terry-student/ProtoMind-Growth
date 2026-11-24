"""Isolated diagnostic replay on di4-* worlds ONLY (strictly separated from fresh di5-* evidence)."""
import json
from pathlib import Path
import sys
import tempfile

from inquiry_004.world import CONDITIONS, World as World004
from world_discovery_b.run import write_new
from .evaluate import arm_score, panel
from .run import CONTRACT, collect, stage_files


def run_di4_diagnostic(output):
    contract = json.loads(CONTRACT.read_bytes())
    c004 = json.loads((Path(__file__).resolve().parent.parent / "inquiry_004/contract.json").read_bytes())
    output.mkdir()
    summary = {}
    with tempfile.TemporaryDirectory(prefix="di5-on-di4-diag-") as stage:
        stage = Path(stage)
        stage_files(stage)
        for fam in ("blocked", "low_prob", "drifting", "iid_null"):
            summary[fam] = {}
            for arm in contract["arms"]:
                rows = []
                for wid in c004["worlds"][fam]:
                    w = World004.generate(fam, wid)
                    # Adapt World004 for evaluate.arm_score attribute access
                    rec = collect(w, arm, contract, stage, output, stream_prefix="di4")
                    tag = f"{wid}.{arm}"
                    write_new(output / f"{tag}.resource.json", rec)
                    sh = panel(w, w.score_grid(), contract, "di4-heldout-shifted")
                    og = panel(w, [list(x) for x in CONDITIONS], contract, "di4-heldout-in-domain")
                    # Add joint_gate_prob compat attribute via thin wrapper
                    class Compat:
                        def __getattr__(self, name):
                            if name == "joint_gate_prob":
                                return 0.30 if w.access_mode == "LOW_PROB" else (0.0 if w.access_mode == "BLOCKED" else 1.0)
                            return getattr(w, name)
                    scored, _, _, _ = arm_score(output, Compat(), arm, contract, {tag: rec["journal_sha256"]}, sh, og, "di4")
                    rows.append(scored)
                disc_t = sum(r["discovery"]["discoverable_cells"] for r in rows)
                disc_a = sum(r["discovery"]["discovered_accurate_cells"] for r in rows)
                j_t = sum(r["discovery"]["joint_discoverable_cells"] for r in rows)
                j_a = sum(r["discovery"]["joint_discovered_accurate_cells"] for r in rows)
                summary[fam][arm] = {
                    "brier": sum(r["panels"]["216"]["shifted"]["all"]["brier"] for r in rows) / len(rows),
                    "log_loss": sum(r["panels"]["216"]["shifted"]["all"]["log_loss"] for r in rows) / len(rows),
                    "mean_used_actions": sum(r["resources"]["used_total_actions"] for r in rows) / len(rows),
                    "impossible_joint_requests": sum(r["counts"].get("impossible_joint_requests", 0) for r in rows),
                    "post_warmup_noise_probes": sum(r["counts"].get("post_warmup_noise_probes", 0) for r in rows),
                    "recheck_probes": sum(r["counts"].get("recheck_probes", 0) for r in rows),
                    "discoverable_recall": (disc_a / disc_t) if disc_t else None,
                    "joint_recall": (j_a / j_t) if j_t else None,
                }
    write_new(output / "di4_diagnostic_summary.json", {
        "origin": "ISOLATED_DIAGNOSTIC_ON_PRIOR_DI4_WORLDS_ONLY",
        "excluded_from_di5_evidence": True,
        "summary": summary,
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m inquiry_005.di4_diagnostic NEW_DIAGNOSTIC_DIRECTORY")
    run_di4_diagnostic(Path(sys.argv[1]).resolve())
