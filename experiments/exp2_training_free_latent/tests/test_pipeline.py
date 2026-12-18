"""CPU fixture tests for selection, config/kernel generation, confirmation, struct analysis, and cost consolidation."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _write_run_entry(run_dir: Path, cid: str, split: str, rows: list[dict], *,
                     calibration="none", uses_vocab=False, cond=None, batch_size=64, peak=8.5):
    by_k = {}
    for r in rows:
        by_k.setdefault(str(r["K"]), []).append(r)
    acc_by_k = {
        k: {"n": len(rs), "acc": sum(x["correct"] for x in rs) / len(rs)}
        for k, rs in by_k.items()
    }
    summ = {
        "id": cid, "split": split,
        "cond": cond or {"id": cid, "policy": {"type": "hidden", "source": "post", "transform": "norm", "scale": "mean"}},
        "n": len({r["example_id"] for r in rows}),
        "acc_by_K": acc_by_k, "uses_vocab": uses_vocab, "calibration": calibration,
        "wall_s": 10.0, "peak_mem_gib": peak, "batch_size": batch_size, "diag": True,
    }
    (run_dir / f"{cid}__{split}.summary.json").write_text(json.dumps(summ), encoding="utf-8")
    with open(run_dir / f"{cid}__{split}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _row(eid, k, correct, *, pred=1, n_thought=0, n_latent=None, n_answer=3,
         forward=None, vocab=None, argmax=None, kv=80):
    lat = k if n_latent is None else n_latent
    fwd = (1 + lat + n_thought + 1 + max(n_answer - 1, 0)) if forward is None else forward
    vp = n_answer if vocab is None else vocab
    am = n_answer if argmax is None else argmax
    return {
        "example_id": eid, "K": k, "pred": pred, "correct": bool(correct),
        "n_thought": n_thought, "n_latent": lat, "n_answer": n_answer,
        "forward_passes": fwd, "vocab_proj": vp, "argmax_ops": am, "kv_entries": kv,
    }


def _run(script, *args, env=None):
    e = dict(os.environ, **(env or {}))
    return subprocess.run([PY, str(ROOT / "scripts" / script), *map(str, args)],
                          cwd=ROOT, env=e, capture_output=True, text=True)


def test_consolidate_matches_timings_and_guards_metadata(tmp_path):
    run_dir = tmp_path / "stage3"
    ana_dir = tmp_path / "ana"
    run_dir.mkdir()
    ana_dir.mkdir()
    (run_dir / "meta_g0.json").write_text(json.dumps({"model_id": "Qwen/Qwen3-1.7B", "dtype": "float32"}), encoding="utf-8")
    (ana_dir / "stability.csv").write_text(
        "id,split,step,n_active,cos_prev,pair_cos,eff_rank\nVF,test,15,4,0.91,0.42,12.3\n", encoding="utf-8"
    )
    sel = {
        "vf": {"id": "B8lin_post_dev", "K": 16, "policy": {"type": "linsoft", "scale": "dev"}},
        "voc": {"id": "B6_soft_T1", "K": 32, "policy": {"type": "soft", "T": 1.0}},
        "cal": {"id": "B8cal_post", "K": 8, "policy": {"type": "hidden", "source": "post", "transform": "cal"}},
        "a6": {"id": "A6_pause_dot", "policy": {"type": "pause", "token": "."}},
        "p4_raw": {"id": "B1_post_raw", "policy": {"type": "hidden", "source": "post", "transform": "raw"}},
        "p5": {"id": "B4_L14_mean", "K": 16, "policy": {"type": "hidden", "source": 14, "transform": "norm"}, "role": "intermediate"},
    }
    sel_path = tmp_path / "selection.json"
    sel_path.write_text(json.dumps(sel), encoding="utf-8")

    # VF at K=0, 16, 64; VOC at K=16 and 32; A5_greedy at 16 and 64; A3_cot_concise with eos_stop (n_answer=0)
    _write_run_entry(run_dir, "VF", "test", [
        *[_row(f"e{i}", 0, i < 1) for i in range(4)],
        *[_row(f"e{i}", 16, i < 3) for i in range(4)],
        *[_row(f"e{i}", 64, i < 2) for i in range(4)],
    ])
    _write_run_entry(run_dir, "VOC", "test", [
        *[_row(f"e{i}", 16, i < 2, vocab=19, argmax=3) for i in range(4)],
        *[_row(f"e{i}", 32, i < 4, vocab=35, argmax=3) for i in range(4)],
    ], uses_vocab=True)
    _write_run_entry(run_dir, "A5_greedy", "test", [
        *[_row(f"e{i}", 16, i < 3, n_thought=16, n_latent=0, vocab=19, argmax=19) for i in range(4)],
        *[_row(f"e{i}", 64, i < 4, n_thought=40, n_latent=0, vocab=43, argmax=43) for i in range(4)],
    ], uses_vocab=True)
    _write_run_entry(run_dir, "A3_cot_concise", "test", [
        _row(f"e{i}", 384, True, n_thought=50, n_latent=0, n_answer=0, forward=50, vocab=50, argmax=50, kv=110)
        for i in range(4)
    ], uses_vocab=True)

    t1 = tmp_path / "timing_g0.json"
    t2 = tmp_path / "timing_g1.json"
    t1.write_text(json.dumps([
        {"id": "VF", "K": 16, "batch_size": 16, "sec_per_batch": [2.0, 2.2], "mean_steps": 16.0, "peak_mem_gib": 8.0},
        {"id": "VF", "K": 64, "batch_size": 16, "sec_per_batch": [6.0, 6.0], "mean_steps": 64.0, "peak_mem_gib": 8.5},
        {"id": "VOC", "K": 16, "batch_size": 16, "sec_per_batch": [2.5, 2.5], "mean_steps": 16.0, "peak_mem_gib": 8.2},
        {"id": "A5_greedy", "K": 64, "batch_size": 16, "sec_per_batch": [5.0, 5.0], "mean_steps": 40.0, "peak_mem_gib": 8.4},
    ]), encoding="utf-8")
    t2.write_text(json.dumps([
        {"id": "VF", "K": 16, "batch_size": 16, "sec_per_batch": [1.8, 2.0], "mean_steps": 16.0, "peak_mem_gib": 8.3},
    ]), encoding="utf-8")

    out_md = tmp_path / "table.md"
    p = _run("consolidate.py", run_dir, ana_dir, out_md, "--selection", sel_path, "--timing", t1, t2)
    assert p.returncode == 0, p.stderr
    md = out_md.read_text(encoding="utf-8")
    assert "| VF@16 |" in md and "| VOC@16 |" in md and "| VOC@32 |" in md
    # merged VF@16 bs=16 has 4 samples (mean 2.00000), peak 8.30, ratio 1 (기준)
    assert "| VF@16 | 16 | 4 | 2.00000 |" in md and "| 8.30 | VF@16 | 1 (기준) |" in md
    # VOC@16 bs=16 is 2.5 / 2.0 = 1.2500 (단축 없음) vs VF@16
    assert "| VOC@16 | 16 | 2 | 2.50000 |" in md and "1.2500 (단축 없음)" in md
    # A5_greedy@64 compares against VF@64 (5.0 / 6.0 = 0.8333 단축)
    assert "| A5_greedy@64 | 16 | 2 | 5.00000 |" in md and "| VF@64 | 0.8333 (단축) |" in md
    # A3_cot_concise eos_stop: n_answer=0 -> intermediate vocab = 50.00 / 50.00
    assert "| A3_cot_concise@384 | 없음 | 없음 |" in md and "| 50.00 / 50.00 |" in md

    # guard: wrong model_id/dtype rejected
    (run_dir / "meta_g1.json").write_text(json.dumps({"model_id": "Qwen/Qwen3-4B", "dtype": "float16"}), encoding="utf-8")
    p_bad = _run("consolidate.py", run_dir, ana_dir, out_md, "--selection", sel_path)
    assert p_bad.returncode != 0 and "Qwen3-1.7B float32" in p_bad.stderr
    (run_dir / "meta_g1.json").unlink()

    # guard: duplicate example_id rejected
    _write_run_entry(run_dir, "VF", "test", [_row("e0", 16, True), _row("e0", 16, False)])
    p_dup = _run("consolidate.py", run_dir, ana_dir, out_md, "--selection", sel_path)
    assert p_dup.returncode != 0 and "Duplicate example_id" in p_dup.stderr


def test_select_configs_and_kernel_generation(tmp_path):
    dev_dir = tmp_path / "dev_run"
    dev_dir.mkdir()
    # B8lin_post_dev wins VF at K=128 (testing K*>64 path too); B6_soft_T1 wins VOC at K=16
    def add(cid, pol, accs):
        rows = []
        for k, n_ok in accs.items():
            for i in range(10):
                rows.append(_row(f"d{i}", k, i < n_ok))
        _write_run_entry(dev_dir, cid, "dev", rows, cond={"id": cid, "policy": pol})

    add("B1_post_raw", {"type": "hidden", "source": "post", "transform": "raw"}, {0: 2, 16: 2, 128: 2})
    add("B2_post_mean", {"type": "hidden", "source": "post", "transform": "norm", "scale": "mean"}, {0: 2, 16: 4, 128: 5})
    add("B8lin_post_dev", {"type": "linsoft", "scale": "dev"}, {0: 2, 16: 4, 128: 6})
    add("B4_L14_mean", {"type": "hidden", "source": 14, "transform": "norm", "scale": "mean"}, {0: 2, 16: 5})
    add("B8cal_post", {"type": "hidden", "source": "post", "transform": "cal"}, {0: 2, 16: 5})
    add("B6_soft_T1", {"type": "soft", "T": 1.0}, {0: 2, 16: 7})
    add("A6_pause_dot", {"type": "pause", "token": "."}, {0: 2, 16: 3, 128: 3})
    add("A6_pause_nl", {"type": "pause", "token": "\n"}, {0: 2, 16: 4})  # missing K=128!

    sel_out = tmp_path / "selection.json"
    p_miss = _run("select_stage3.py", dev_dir, sel_out)
    assert p_miss.returncode != 0 and "A6_pause_nl" in p_miss.stderr

    # Fill missing pause at K=128 and re-run selection
    add("A6_pause_nl", {"type": "pause", "token": "\n"}, {0: 2, 16: 4, 128: 4})
    p_ok = _run("select_stage3.py", dev_dir, sel_out)
    assert p_ok.returncode == 0, p_ok.stderr
    sel = json.loads(sel_out.read_text(encoding="utf-8"))
    assert sel["vf"]["id"] == "B8lin_post_dev" and sel["vf"]["K"] == 128
    assert sel["a6"]["id"] == "A6_pause_nl"
    assert sel["p4_raw"]["id"] == "B1_post_raw"
    assert sel["p5"]["id"] == "B4_L14_mean" and sel["p5"]["role"] == "intermediate"

    cfg_dir = tmp_path / "configs"
    env = {"EXP2_SELECTION": str(sel_out), "EXP2_CONFIG_DIR": str(cfg_dir)}
    for st in ("stage3_confirm", "stage4_struct", "stage4_timing", "stage5_qwen3_4b"):
        r = _run("make_configs.py", st, env=env)
        assert r.returncode == 0, (st, r.stderr)

    s3 = json.loads((cfg_dir / "stage3_confirm.json").read_text(encoding="utf-8"))
    voc_s3 = next(c for c in s3["conditions"] if c["id"] == "VOC")
    assert 128 in voc_s3["K"] and 16 in voc_s3["K"]

    s4t = json.loads((cfg_dir / "stage4_timing.json").read_text(encoding="utf-8"))
    timed = {(c["id"], c["K"]) for c in s4t["conditions"]}
    assert ("VF", 128) in timed and ("VOC", 128) in timed and ("VOC", 16) in timed

    # Check make_kernel uses cfg model_id/revision (not hardcoded 1.7B)
    ktext = (ROOT / "scripts" / "make_kernel.py").read_text(encoding="utf-8")
    assert 'cfg.get("model_id"' in ktext and 'cfg.get("revision"' in ktext


def test_phase_g_analysis_paired_controls(tmp_path):
    run_dir = tmp_path / "stage4"
    run_dir.mkdir()
    _write_run_entry(run_dir, "G_explicit", "test", [
        *[_row(f"e{i}", 0, i < 1, n_thought=0, n_latent=0) for i in range(6)],
        *[_row(f"e{i}", 64, i < 5, n_thought=40, n_latent=0, vocab=43, argmax=43) for i in range(6)],
    ], uses_vocab=True)
    _write_run_entry(run_dir, "G_digits_post", "test", [
        *[_row(f"e{i}", 0, i < 1, n_thought=0, n_latent=0) for i in range(6)],
        *[_row(f"e{i}", 64, i < 4, n_thought=30, n_latent=10, vocab=43, argmax=43) for i in range(6)],
    ], uses_vocab=True)
    _write_run_entry(run_dir, "G_digits_pause", "test", [
        *[_row(f"e{i}", 0, i < 1, n_thought=0, n_latent=0) for i in range(6)],
        *[_row(f"e{i}", 64, i < 2, n_thought=30, n_latent=10, vocab=43, argmax=43) for i in range(6)],
    ], uses_vocab=True)
    out_json = tmp_path / "phase_g.json"
    p = _run("phase_g_analysis.py", run_dir, out_json)
    assert p.returncode == 0, p.stderr
    d = json.loads(out_json.read_text(encoding="utf-8"))
    assert abs(d["summary"]["G_digits_post"]["64"]["acc"] - 4 / 6) < 1e-9
    assert abs(d["comparisons"]["G_digits_post_vs_G_digits_pause@64"]["diff"] - 2 / 6) < 1e-9
    assert abs(d["comparisons"]["G_digits_post@64_vs_G_explicit"]["diff"] - (-1 / 6)) < 1e-9

