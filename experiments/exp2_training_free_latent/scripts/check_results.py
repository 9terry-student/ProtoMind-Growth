"""Verify held-out payload, row coverage and scores. Additional comparisons are exploratory only."""
import base64
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import by_K, compare, load_run


def data(split):
    with (ROOT / "data" / f"{split}.jsonl").open(encoding="utf-8") as f:
        return list(map(json.loads, f))


def canonical(t):
    if "val" in t:
        return str(t["val"])
    a, b = canonical(t["left"]), canonical(t["right"])
    if t["op"] in ("+", "*") and a > b:
        a, b = b, a
    return f"({a}{t['op']}{b})"


def audit(run, launcher, outputs):
    env = json.loads((run / "env.json").read_text(encoding="utf-8"))
    raw = base64.b64decode(re.search(r'PAYLOAD = "([^"]+)"', launcher.read_text(encoding="utf-8"))[1])
    assert hashlib.sha256(raw).hexdigest() == env["payload_sha256"]
    assert env["tests_real_rc"] == 0 and env["return_codes"] == [0, 0]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        cfg = json.loads(z.read(env["config"]))
        assert cfg == json.loads((ROOT / env["config"]).read_text(encoding="utf-8"))
        for name in z.namelist():
            if name.startswith("data/"):
                assert z.read(name) == (ROOT / name).read_bytes()
    expected = {}
    for c in cfg["conditions"]:
        for split, opts in c.get("splits", cfg["splits"]).items():
            expected[c["id"], split] = (c, opts)
    assert set(expected) == set(outputs)
    total = 0
    for (cid, split), (c, opts) in expected.items():
        v = outputs[cid, split]
        answers = {x["example_id"]: x["final_answer"] for x in data(split)[:opts.get("limit")]}
        ks = opts.get("K", c["K"])
        assert v["summary"]["n"] == len(answers)
        assert len(v["rows"]) == len(answers) * len(ks)
        assert (run / f"{cid}__{split}.diag.npz").is_file()
        for k in ks:
            rows = by_K(v["rows"], k)
            assert rows.keys() == answers.keys()
            for suffix in ("", "_free"):
                for i, x in rows.items():
                    assert (x["pred" + suffix] == answers[i]) == x["correct" + suffix]
                score = sum(x["correct" + suffix] for x in rows.values()) / len(rows)
                assert v["summary"]["acc_by_K"][str(k)]["acc" + suffix] == score
            total += len(rows)
    return {"payload": env["payload_sha256"], "condition_splits": len(outputs), "records": total,
            "launcher_seconds": env["finished"] - env["started"]}


def additional(outputs):
    def get(cid, k):
        return by_K(outputs[cid, "test"]["rows"], k)

    a, b = get("VOC", 256), get("A5_greedy", 256)
    vf, zero, pause, shuffle = get("VF", 16), get("VF", 0), get("A6", 16), get("A9_shuffle_VF", 16)
    explicit = get("A3_cot_concise", 384)
    dev = {canonical(d["expression_tree"]) for d in data("dev")}
    test = data("test")
    ids = [r["example_id"] for r in test]
    clean = [r["example_id"] for r in test if canonical(r["expression_tree"]) not in dev]
    d = np.array([int(vf[i]["correct"]) - int(shuffle[i]["correct"]) for i in ids])
    blocks = d.reshape(2, -1).mean(axis=0)
    means = np.random.default_rng(0).choice(blocks, (10000, len(blocks))).mean(axis=1)
    result = {"VOC_minus_A5_256": compare(a.values(), 256, b.values(), 256),
              "agreement_256": sum(a[i]["pred"] == b[i]["pred"] for i in ids) / len(ids),
              "VF_minus_shuffle_paired_donor_blocks_ci": np.percentile(means, [2.5, 97.5]).tolist(),
              "excluded_dev_commutative_overlap": len(ids) - len(clean),
              "clean_VF_minus_K0": compare([vf[i] for i in clean], 16, [zero[i] for i in clean], 0),
              "clean_VF_minus_pause": compare([vf[i] for i in clean], 16, [pause[i] for i in clean], 16),
              "examples": {}}
    for r in test:
        i = r["example_id"]
        desc = (zero[i]["correct"], vf[i]["correct"], shuffle[i]["correct"], explicit[i]["correct"])
        if desc in {(False, True, False, True), (True, False, True, True), (False, False, False, True)}:
            result["examples"].setdefault(str(desc), {
                "id": i, "expr": r["original_expression"], "truth": r["final_answer"],
                "pred_K0_VF_pause_shuffle_A3": [x[i]["pred"] for x in (zero, vf, pause, shuffle, explicit)]})
    return result


if __name__ == "__main__":
    run, launcher, out = map(Path, sys.argv[1:])
    outputs = load_run(run)
    result = audit(run, launcher, outputs)
    if ("VF", "test") in outputs:
        result["post_hoc"] = additional(outputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
