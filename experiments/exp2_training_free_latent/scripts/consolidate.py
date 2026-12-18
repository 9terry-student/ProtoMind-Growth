"""Qwen3-1.7B fp32: Stage 3 accuracy and optional Stage 4 measured inference costs."""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import acc_ci, by_K, load_run  # noqa: E402

KV_BYTES_PER_ENTRY = 2 * 28 * 8 * 128 * 4
NA = "미측정"


def selected(sel):
    k = sel["vf"]["K"]
    rows = [("VF", k), ("VF", 0), ("VF", 64), ("A6", k), ("A7_random", k),
            ("A8_static_VF", k), ("A9_shuffle_VF", k), ("VOC", k), ("VOC", sel["voc"]["K"]),
            ("CAL", sel["cal"]["K"]), ("P5", sel["p5"]["K"]), ("A5_greedy", k),
            ("A5_greedy", 64), ("A5_greedy", sel["voc"]["K"]), ("A2_cot_think", 1536), ("A3_cot_concise", 384),
            ("A4_cot_rewrite", 384)]
    if "p4_raw" in sel:
        rows.append(("P4_raw", k))
    return list(dict.fromkeys(rows))


def fmt(x, digits=2):
    return f"{x:.{digits}f}" if x is not None and math.isfinite(x) else NA


def stability(st, cid, split, k):
    if not k:
        return "해당 없음"
    if st.empty:
        return NA
    g = st[(st.id == cid) & (st.split == split) & (st.step == k - 1)]
    if g.empty:
        return NA
    r = g.iloc[0]
    return " / ".join(fmt(r.get(key), digits) for key, digits in
                      [("n_active", 0), ("cos_prev", 2), ("pair_cos", 2), ("eff_rank", 1)])


def timings(paths):
    groups = defaultdict(list)
    for path in paths:
        for r in json.loads(path.read_text(encoding="utf-8")):
            groups[r["id"], r["K"], r["batch_size"]].append(r)
    result = {}
    for key, group in groups.items():
        samples = [t for r in group for t in r["sec_per_batch"]]
        if not samples:
            continue
        if not all(math.isfinite(t) and t > 0 for t in samples):
            raise ValueError(f"Invalid batch latency: {key}")
        peak = max((r["peak_mem_gib"] for r in group if r.get("peak_mem_gib") is not None), default=None)
        steps = sum(len(r["sec_per_batch"]) * r["mean_steps"] for r in group if r["sec_per_batch"])
        mean = statistics.mean(samples)
        sd = statistics.stdev(samples) if len(samples) > 1 else None
        result[key] = (mean, f"{len(samples)} | {fmt(mean, 5)} | {fmt(sd, 5)} | "
                            f"{fmt(key[2] / mean)} | {fmt(steps / len(samples))} | {fmt(peak)}")
    return result


def budget(a, b, field):
    delta = [field(x) - field(y) for x, y in zip(a, b)]
    return f"{sum(delta):+d} / {delta.count(0)}"


def comparison(label, ref, a, b):
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return f"| {label} − {ref} | 0 | " + f"{NA} | " * 5
    x, y = [a[i] for i in ids], [b[i] for i in ids]
    diff = sum(r["correct"] - s["correct"] for r, s in zip(x, y)) / len(ids)
    fields = [lambda r: r["forward_passes"], lambda r: r["n_thought"] + r["n_answer"],
              lambda r: r["n_latent"] + r["n_thought"], lambda r: r["vocab_proj"]]
    return f"| {label} − {ref} | {len(ids)} | {diff * 100:+.2f} | " + " | ".join(
        budget(x, y, f) for f in fields) + " |"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("analysis_dir", type=Path, help="directory containing optional stability.csv")
    ap.add_argument("out_md", type=Path)
    ap.add_argument("--timing", nargs="+", type=Path, default=[], help="Stage 4 test timing_g*.json files")
    ap.add_argument("--split", default="test")
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--rows", help="comma list of id@K, first row is budget reference")
    choice.add_argument("--selection", type=Path, help="frozen configs/selection.json for Stage 3 test")
    a = ap.parse_args()
    if a.split != "test" and (a.timing or a.selection):
        ap.error("Stage 4 timing and the full selected panel apply only to test; use --rows without --timing")
    if a.selection:
        keys = selected(json.loads(a.selection.read_text(encoding="utf-8")))
    else:
        keys = [(cid, int(k)) for cid, k in (item.strip().rsplit("@", 1) for item in a.rows.split(","))]
    for directory in {a.run_dir, *(p.parent for p in a.timing)}:
        for path in directory.glob("meta_g*.json"):
            meta = json.loads(path.read_text(encoding="utf-8"))
            if meta["model_id"] != "Qwen/Qwen3-1.7B" or meta["dtype"] != "float32":
                ap.error(f"Expected Qwen3-1.7B float32: {path}")
    res = load_run(a.run_dir)
    try:
        st = pd.read_csv(a.analysis_dir / "stability.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        st = pd.DataFrame()
    timing = timings(a.timing)
    lines = [f"# Qwen3-1.7B fp32 · {a.split} 정확도와 추론 비용", "",
             "정확도는 기본 최종 답 기준(Wilson 95% CI). 비용은 예제당 평균이며 K는 전이 상한이다. "
             "이산 토큰은 생성한 사고와 별도 답의 합이다. EOS로 끝난 본문에서 채점한 경우 별도 답은 0이다.", "",
             "| 조건@K | 추가 학습 | 통계 보정 | 정확도 [95% CI] (n) | 이산 사고 / 답 | 잠재 단계 | "
             "forward | 어휘 투영 중간 / 전체 | argmax 중간 / 전체 | 논리 KV 항목 / MiB | "
             "진단 실행 배치 / 피크 GiB | K번째 활성 n / cos_prev / pair_cos / eff_rank |",
             "|" + "---|" * 12]
    panel = {}
    for cid, k in keys:
        label = f"{cid}@{k}"
        v = res.get((cid, a.split))
        rows = [r for r in v["rows"] if r["K"] == k] if v else []
        panel[cid, k] = by_K(rows, k)
        if not rows:
            lines.append(f"| {label} | " + f"{NA} | " * 11)
            continue
        s = v["summary"]
        acc, (lo, hi), n = acc_ci(rows, k)
        if n != len(rows):
            ap.error(f"Duplicate example_id: {label}")

        def mean(field):
            return sum(r[field] for r in rows) / n

        ans, vocab, argmax, kv = map(mean, ["n_answer", "vocab_proj", "argmax_ops", "kv_entries"])
        cal = {"none": "없음", "dev_unsupervised": "dev 비지도"}.get(s["calibration"], s["calibration"])
        lines.append(f"| {label} | 없음 | {cal} | {acc:.3f} [{lo:.3f}, {hi:.3f}] ({n}) | "
                     f"{mean('n_thought'):.2f} / {ans:.2f} | {mean('n_latent'):.2f} | "
                     f"{mean('forward_passes'):.2f} | {vocab - ans:.2f} / {vocab:.2f} | "
                     f"{argmax - ans:.2f} / {argmax:.2f} | {kv:.2f} / {kv * KV_BYTES_PER_ENTRY / 2 ** 20:.2f} | "
                     f"{s.get('batch_size', NA)} / {fmt(s.get('peak_mem_gib'))} | {stability(st, cid, a.split, k)} |")
    lines += ["", "논리 KV는 항목당 2×28층×8헤드×128차원×4바이트로 계산하며 패딩·할당 여유분을 제외한다. "
              "진단 피크는 조건·분할 전체(K 공통)이며 단일 K 추론 피크가 아니다.", "",
              "## 공통 문항의 실사용 예산 차이", "",
              "각 비용 칸은 **총량 차이 / 문항별 비용이 같은 수**다. 총량 차이 0이라도 모든 문항이 같은 것은 아니다. "
              "전이는 잠재 단계와 이산 사고의 합이다. 조기 종료와 답 길이로 같은 K에서도 비용은 달라진다. "
              "정확도 차이는 기술 통계이며 확증 검정을 대체하지 않는다.", "",
              "| 조건 − 기준 | 공통 n | 정확도 차이(%p) | forward | 생성 이산 토큰 | 전이 | 어휘 투영 |",
              "|" + "---|" * 7]
    refs = {}
    for key in keys[1:]:
        cid, k = key
        ref = keys[0]
        if a.selection and cid == "A5_greedy":
            ref = ("VF", k) if ("VF", k) in panel else ("VOC", k)
        refs[key] = ref
        lines.append(comparison(f"{cid}@{k}", f"{ref[0]}@{ref[1]}", panel[key], panel[ref]))
    if not timing:
        lines += ["", "## 진단 포함 실측 시간", "",
                  "단일 K의 독립 timing은 미실행이다. 아래 시간은 같은 궤적의 여러 K, 두 답변 방식, "
                  "진단 연산을 모두 포함한 조건 전체의 경과 시간이다. 독립 추론 지연이나 가속률로 해석하지 않는다.", "",
                  "| 조건 | 측정 K 전체 | n | 배치 | 전체 초 | 초/문항(처리량 역수) |",
                  "|---|---|---|---|---|---|"]
        for (cid, split), v in res.items():
            if split == a.split:
                s = v["summary"]
                ks = ", ".join(s["acc_by_K"])
                lines.append(f"| {cid} | {ks} | {s['n']} | {s['batch_size']} | {s['wall_s']:.2f} | "
                             f"{s['wall_s'] / s['n']:.4f} |")
        a.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    lines += ["", "## 단일 K 추론 실측", "",
              "Stage 4는 진단 없이 CUDA 동기화 후 워밍업을 제외한 배치 시간이다. "
              "동일 조건·K·배치의 원시 반복을 합산하고 표본 표준편차와 최대 할당 피크(워밍업 포함)를 보고한다. "
              "처리량은 배치 크기 / 평균 초다. 정확도 표본과 시간 측정 표본은 다를 수 있다.", "",
              "같은 배치에서 기준 대비 평균 지연 비율이 1 이하이면 기준 시간 예산 이내다. "
              "이는 계산 비용의 근사 비교이며, 같은 시간으로 제한해 정확도를 다시 측정한 결과는 아니다. "
              "비율이 1 이상이면 평균 기준 단축 없음이다. 투영·토큰 감소만으로 가속이나 유의성을 판단하지 않는다. "
              "FLOPs·에너지: 미측정.", "",
              "| 조건@K | 배치 | 반복 | 평균 초/배치 | 표준편차 초 | 예제/초 | 평균 전이 | 추론 피크 GiB | 기준 | 지연 비율 |",
              "|" + "---|" * 10]
    batches = sorted({1, 16} | {bs for cid, k, bs in timing if (cid, k) in panel})
    for key in keys:
        ref = refs.get(key, key)
        for bs in batches:
            t, cells = timing.get((*key, bs), (None, " | ".join([NA] * 6)))
            base = timing.get((*ref, bs))
            ratio = NA
            if t and base:
                ratio = f"{t / base[0]:.4f} ({'단축' if t < base[0] else '단축 없음'})" if key != ref else "1 (기준)"
            lines.append(f"| {key[0]}@{key[1]} | {bs} | {cells} | {ref[0]}@{ref[1]} | {ratio} |")
    a.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(a.out_md)


if __name__ == "__main__":
    main()
