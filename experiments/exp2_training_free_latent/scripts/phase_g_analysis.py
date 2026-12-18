"""Phase G (partial/hybrid latent replacement inside explicit CoT) analysis on test (n=500).

python scripts/phase_g_analysis.py <stage4_run_dir> <out_json>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import acc_ci, by_K, compare, load_run  # noqa: E402


def main():
    run_dir, out = sys.argv[1], Path(sys.argv[2])
    res = load_run(run_dir)
    g_cids = sorted(cid for cid, split in res if split == "test" and cid.startswith("G_"))
    summary = {}
    for cid in g_cids:
        rows = res[(cid, "test")]["rows"]
        by_k = {}
        for k in sorted({r["K"] for r in rows}):
            acc, ci, n = acc_ci(rows, k)
            rk = list(by_K(rows, k).values())
            eos = [r for r in rk if r.get("eos_stop")]
            by_k[str(k)] = {
                "n": n, "acc": acc, "ci95": list(ci),
                "parse_fail": sum(r["pred"] is None for r in rk) / max(n, 1),
                "mean_thought": sum(r["n_thought"] for r in rk) / max(n, 1),
                "mean_latent": sum(r["n_latent"] for r in rk) / max(n, 1),
                "mean_forward": sum(r["forward_passes"] for r in rk) / max(n, 1),
                "mean_vocab_proj": sum(r["vocab_proj"] for r in rk) / max(n, 1),
                "mean_argmax": sum(r["argmax_ops"] for r in rk) / n,
                "mean_answer": sum(r["n_answer"] for r in rk) / n,
                "eos_count": len(eos),
                "eos_text_differs": sum(r["pred_cot"] != r["pred"] for r in eos),
                "marker_count": sum(bool(r.get("marker_stop")) for r in rk),
                "limit_count": sum(not r.get("stopped") for r in rk),
                "mean_kv": sum(r["kv_entries"] for r in rk) / max(n, 1),
                "stopped_rate": sum(bool(r.get("stopped")) for r in rk) / max(n, 1),
            }
        summary[cid] = by_k

    comparisons = {}
    def add_cmp(name, ca, ka, cb, kb):
        if (ca, "test") in res and (cb, "test") in res:
            ra, rb = by_K(res[(ca, "test")]["rows"], ka), by_K(res[(cb, "test")]["rows"], kb)
            if ra and set(ra) == set(rb):
                comparisons[name] = compare(list(ra.values()), ka, list(rb.values()), kb)

    for cid in g_cids:
        ref = "G_rewrite_explicit" if cid.startswith("G_rewrite_") else "G_explicit"
        ks = sorted({r["K"] for r in res[(cid, "test")]["rows"]})
        for k in ks:
            if k > 0 and 0 in ks:
                add_cmp(f"{cid}@{k}_vs_K0", cid, k, cid, 0)
            if cid != ref and (ref, "test") in res:
                add_cmp(f"{cid}@{k}_vs_{ref}", cid, k, ref, k)

    # Information-dependence controls for Phase G at every shared K > 0
    control_pairs = [
        ("G_even50_post", "G_even50_pause"),
        ("G_even50_softT1", "G_even50_pause"),
        ("G_even50_softT2", "G_even50_pause"),
        ("G_digits_post", "G_digits_pause"),
        ("G_digits_post", "G_digits_random"),
        ("G_digits_softT1", "G_digits_pause"),
        ("G_digits_softT1", "G_digits_random"),
    ]
    for a, b in control_pairs:
        if (a, "test") in res and (b, "test") in res:
            ks = sorted({r["K"] for r in res[(a, "test")]["rows"]} & {r["K"] for r in res[(b, "test")]["rows"]})
            for k in ks:
                if k > 0:
                    add_cmp(f"{a}_vs_{b}@{k}", a, k, b, k)

    payload = {"summary": summary, "comparisons": comparisons}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for cid in g_cids:
        ks = " ".join(f"K{k}={v['acc']:.3f}" for k, v in summary[cid].items())
        print(f"{cid:24s} {ks}")


if __name__ == "__main__":
    main()
