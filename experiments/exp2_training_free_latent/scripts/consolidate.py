"""Consolidated comparison table (deliverable): one row per (condition, K) of interest on one split.

python scripts/consolidate.py <run_dir> <analysis_dir_with_stability.csv> <out_md> [--timing <timing json> ...]
     [--split test] [--rows VF@16,A6@16,...]
KV bytes use the fp32 Qwen3-1.7B cache: 2 (K,V) x 28 layers x 8 KV heads x 128 dims x 4 bytes per entry.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import acc_ci, load_run  # noqa: E402

KV_BYTES_PER_ENTRY = 2 * 28 * 8 * 128 * 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("analysis_dir")
    ap.add_argument("out_md")
    ap.add_argument("--timing", nargs="*", default=[])
    ap.add_argument("--split", default="test")
    ap.add_argument("--rows", required=True, help="comma list of id@K")
    a = ap.parse_args()
    res = load_run(a.run_dir)
    st = pd.read_csv(Path(a.analysis_dir) / "stability.csv") if (Path(a.analysis_dir) / "stability.csv").exists() else None
    timing = {}
    for t in a.timing:
        for r in json.load(open(t)):
            timing.setdefault(r["id"], {})[r["batch_size"]] = r
    lines = ["| 조건@K | 추가 학습 | 통계 보정 | 중간 discrete token | 중간 vocab projection | latent step | 정확도 [95% CI] | "
             "forward pass | KV entry (MiB) | peak mem GiB (진단 실행) | 지연 s/batch16 · s/ex(b=1) | 안정성(마지막 step) |",
             "|" + "---|" * 12]
    for item in a.rows.split(","):
        cid, K = item.rsplit("@", 1)
        K = int(K)
        v = res[(cid, a.split)]
        s, rows = v["summary"], [r for r in v["rows"] if r["K"] == K]
        acc, (lo, hi), n = acc_ci(v["rows"], K)
        mean = lambda f: sum(r[f] for r in rows) / len(rows)
        vocab_mid = mean("vocab_proj") - mean("n_answer")
        kv = mean("kv_entries")
        stab = ""
        if st is not None:
            g = st[(st.id == cid) & (st.split == a.split) & (st.step == K - 1)]
            if len(g):
                g = g.iloc[0]
                stab = f"cos_prev {g.get('cos_prev', float('nan')):.2f}, pair_cos {g.get('pair_cos', float('nan')):.2f}, " \
                       f"eff_rank {g.get('eff_rank', float('nan')):.1f}"
        tm = timing.get(cid, {})
        lat = " · ".join(f"{tm[b]['mean_sec_per_batch']:.2f}" for b in (16, 1) if b in tm) or "미측정"
        lines.append(f"| {cid}@{K} | 없음 | {s['calibration']} | {mean('n_thought'):.1f} | "
                     f"{'있음' if s['uses_vocab'] else '없음'} ({vocab_mid:.1f}) | {mean('n_latent'):.1f} | "
                     f"{acc:.3f} [{lo:.3f}, {hi:.3f}] (n={n}) | {mean('forward_passes'):.1f} | "
                     f"{kv:.0f} ({kv * KV_BYTES_PER_ENTRY / 2 ** 20:.1f}) | {s['peak_mem_gib']:.2f} | {lat} | {stab} |")
    Path(a.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
