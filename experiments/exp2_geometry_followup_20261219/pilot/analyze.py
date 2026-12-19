"""GP1 exploratory comparisons fixed by PREREG_KO.md (F1-A/B, F2, 해석 한계).

usage: python analyze.py RESULTS_DIR OUT_JSON
RESULTS_DIR holds protocol.json and the NN_<arm>.json mirror files. Gold answers are read only
inside `score`, after every prediction has been collected. n is small: everything here is
descriptive (paired wins/losses, differences, denominators); no test, CI or equivalence claim.
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

FULL = ["A", "E:0.25:fixed", "F:0.25:fixed", "G:0.25:fixed", "B", "C", "D", "H:0.25:fixed"]
DEPTH = ["normal", "NR2", "Rotate", "Pause16", "Reverse", "PL2", "NR1",
         "Scale2", "Reinject2", "Preserve2", "PL1", "PL4", "NR4"]
DRAWS = 4
LAMBDAS = ["0.25", "0.5", "0.75", "1"]
LOCAL = ["N:0.5", "N:0.25", "N:0.75", "TokenRawNorm",
         *[f"R:{q}:{j}" for q in LAMBDAS for j in range(DRAWS)],
         "S", "Token:0.5", "Native:0.5", "Token:2", "Native:2", "NativeRawNorm",
         "Soft", "Dot", "E:0.25:raw", "F:0.25:raw", "G:0.25:raw"]
NON_ROW = ["structure", "gate1", "gate2", "bank"]
E, F, G, H = "E:0.25:fixed", "F:0.25:fixed", "G:0.25:fixed", "H:0.25:fixed"
F1_METRICS = ["correct", "kept", "kl", "delta_logp", "digit_margin", "nearest_changed"]
LOCAL_METRICS = ["kept", "kl", "delta_logp", "nearest_changed"]
F2_NAMED = [("NR2", "normal"), ("NR2", "Rotate"), ("NR2", "Pause16"),
            ("NR2", "NR1"), ("NR2", "Reverse"), ("NR2", "PL2"),
            *[(x, ref) for ref in ("PL2", "NR2") for x in ("Scale2", "Reinject2", "Preserve2")]]
F2_SECONDARY = ["PL1", "PL4", "NR4"]
EVENT = ["position", "token_id", "rope_position", "token_norm", "post_norm", "pre_norm",
         "pre_post_cos", "pre_token_cos", "post_token_cos", "theta", "residual_norm"]
GEOMETRY = ["token_norm", "pre_norm", "post_norm", "pre_post_cos", "pre_token_cos", "post_token_cos",
            "theta_deg", "residual_norm", "after_pre_norm", "after_post_norm", "after_pre_post_cos"]
F1_COSTS = ["discrete", "steps", "forward_passes", "logical_forward_passes", "actual_forwards",
            "diagnostic_forwards", "vocab_proj", "logical_vocab_proj", "actual_vocab_proj",
            "diagnostic_vocab_proj", "kv_entries", "logical_kv_entries", "fixed_len", "n_answer",
            "prompt_len"]
F2_COSTS = ["discrete", "forward_passes", "vocab_proj", "answer_tokens", "prompt_tokens", "fixed_tokens",
            "processed_tokens", "padding", "batch_tail_tokens", "layers_per_token", "layer_calls",
            "prefix_layer_applications", "layer_applications", "valid_layer_applications",
            "kv_bytes", "kv_columns"]
SCORING = ("correct = pred is not None and pred == final_answer (integer equality); frozen EXP2 rule "
           "exp2_training_free_latent/code/exp2/run.py:238, audited in scripts/check_results.py:61. "
           "pred is the integer already parsed by exp2/engine.py Runner.generate_numeric (ANSWER_RE "
           "'anchored'); pred None (no parse, F2 instability) is incorrect.")


def quantiles(values):
    xs = sorted(float(v) for v in values if v is not None)
    if not xs:
        return dict(n=0)

    def q(p):
        k = (len(xs) - 1) * p
        lo = math.floor(k)
        hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

    return dict(n=len(xs), min=xs[0], q25=q(.25), median=q(.5), q75=q(.75), max=xs[-1],
                mean=sum(xs) / len(xs))


def rate(flags):
    flags = [bool(v) for v in flags if v is not None]
    return dict(n=len(flags), count=sum(flags), rate=sum(flags) / len(flags) if flags else None)


def num(v):
    return None if v is None else float(v)


def paired(x, y, ids):
    """x, y: id -> value. Binary values give both/only counts; all give sign counts of x - y."""
    ids = [i for i in ids if x.get(i) is not None and y.get(i) is not None]
    d = [num(x[i]) - num(y[i]) for i in ids]
    out = dict(n=len(ids), x_mean=sum(num(x[i]) for i in ids) / len(ids) if ids else None,
               y_mean=sum(num(y[i]) for i in ids) / len(ids) if ids else None,
               mean_diff=sum(d) / len(d) if d else None, median_diff=quantiles(d).get("median"),
               x_gt_y=sum(v > 0 for v in d), x_lt_y=sum(v < 0 for v in d), tie=sum(v == 0 for v in d))
    if all(isinstance(x[i], bool) and isinstance(y[i], bool) for i in ids):
        out.update(x_count=sum(x[i] for i in ids), y_count=sum(y[i] for i in ids),
                   both=sum(x[i] and y[i] for i in ids), neither=sum(not x[i] and not y[i] for i in ids))
    return out


def sign(v):
    return None if v is None else (v > 0) - (v < 0)


def same_direction(a, b):
    return "tie" if 0 in (a, b) else None if None in (a, b) else a == b


def core_caveats(core_out, alignment):
    """Data-derived labelling for core_EFG; numbers come from the same rows."""
    g = alignment["arms"].get(G, {}).get("q_dot_d_own", {})
    items = core_out.get("items", {})
    differ = [i for i, v in items.items() if len({v[a]["correct"] for a in (E, F, G)}) > 1]
    n = len(core_out.get("sets", {}).get("common_eligible", {}).get("ids", []))
    return dict(
        G_close_to_E=f"G donor direction has q·d_own {g.get('min')}..{g.get('max')} (post_hoc.q_alignment), so G "
                     "is almost the same perturbation as E and E - G is not an informative other-item control "
                     "at this position",
        accuracy_differences=dict(items=differ, n_items=len(differ),
                                  per_item_pp=100 / n if n else None,
                                  note="every E/F/G accuracy difference comes from these items only"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root):
    protocol = json.loads((root / "protocol.json").read_bytes())
    files, arms, checks = {}, {}, {}
    for path in sorted(root.glob("[0-9][0-9]_*.json")):
        item = json.loads(path.read_bytes())
        if item["arm"] in arms:
            raise ValueError(f"duplicate arm {item['arm']}")
        arms[item["arm"]] = item
        files[path.name] = sha(path)
    for path in sorted((root / "checks").glob("[0-9][0-9]_*.json")):
        item = json.loads(path.read_bytes())
        kind, dev = item["arm"].split("@")[0], f"d{item['result']['device']}"
        if dev in checks.setdefault(kind, {}):
            raise ValueError(f"duplicate check {kind} {dev}")
        checks[kind][dev] = dict(item, file=f"checks/{path.name}")
        files[f"checks/{path.name}"] = sha(path)
    files["protocol.json"] = sha(root / "protocol.json")
    return protocol, arms, files, checks


def check_records(arms, checks):
    """structure/gate records: top-level mirrors when present, else per-device checks/ files."""
    out = {}
    for kind in ("structure", "gate1", "gate2"):
        if kind in arms:
            out[kind] = dict(source="top-level mirror", data=arms[kind]["result"]["data"])
        elif kind in checks:
            out[kind] = dict(source="checks/ per device", per_device={
                dev: dict(file=c["file"], attempt=c["attempt"], device=c["result"]["device"], ids=c["ids"],
                          data=c["result"]["data"]) for dev, c in sorted(checks[kind].items())})
    ok = {k: ({"-": v["data"].get("ok")} if "data" in v else
              {d: r["data"].get("ok") for d, r in v["per_device"].items()}) for k, v in out.items()}
    flags = [x for v in ok.values() for x in v.values()]
    summary = dict(ok=ok, all_flagged_ok=all(x is True for x in flags if x is not None) if flags else None,
                   n_flagged=sum(x is not None for x in flags), n_unflagged=sum(x is None for x in flags),
                   note="ok = the record's own 'ok' flag; None where the record has none (CPU structure)")
    return out, summary


def runtime_versions(records):
    s = records.get("structure")
    if not s:
        return None
    keys = ("torch", "transformers", "cuda", "gpu", "allow_tf32")
    pick = lambda d: {k: d[k] for k in keys if k in d}
    return {"-": pick(s["data"])} if "data" in s else {d: pick(r["data"]) for d, r in s["per_device"].items()}


def score(protocol, preds):
    """preds: arm -> id -> pred. Gold is opened here only, after all predictions were read."""
    gold = {r["example_id"]: r["final_answer"] for r in protocol["rows"]}
    return {arm: {i: p is not None and p == gold[i] for i, p in v.items()} for arm, v in preds.items()}


def coverage(protocol, arms, ids):
    order = protocol.get("arms", [])
    out = dict(protocol_arms=len(order), present=sorted(arms), missing_arms=[a for a in order if a not in arms],
               unexpected_arms=sorted(set(arms) - set(order)), rows=len(ids), row_arms={})
    for arm, item in arms.items():
        if arm in NON_ROW:
            continue
        got = [r["example_id"] for r in item["result"]["data"]]
        out["row_arms"][arm] = dict(n=len(got), missing_ids=[i for i in ids if i not in got],
                                    extra_ids=[i for i in got if i not in ids],
                                    ids_field_matches=item["ids"] == got)
    return out


def arm_costs(item, fields):
    rows = item["result"]["data"]
    res = item["result"]
    out = {f: dict(quantiles(r.get(f) for r in rows), sum=sum(r[f] for r in rows if r.get(f) is not None))
           for f in fields if any(f in r for r in rows)}
    for f in ("batch_forward_calls", "batch_vocab_calls"):
        if any(f in r for r in rows):
            out[f] = sorted({r[f] for r in rows if f in r})
    out["arm_level"] = {k: res[k] for k in ("wall", "cpu", "process_peak_bytes", "block_calls",
                                             "row_token_layers") if k in res}
    return out


def f1_tables(arms, correct):
    """arm -> id -> metric dict, eligible rows only; plus per-arm exclusions."""
    table, excluded = {}, {}
    for arm in FULL + LOCAL:
        if arm not in arms:
            continue
        table[arm], excluded[arm] = {}, {}
        for r in arms[arm]["result"]["data"]:
            i = r["example_id"]
            if not r["eligible"]:
                excluded[arm][i] = r["invalid_reason"]
                continue
            v = {m: r.get(m) for m in F1_METRICS if m != "correct"}
            v["correct"] = correct[arm][i] if arm in FULL else None
            v["match"] = r.get("match")
            table[arm][i] = v
    return table, excluded


def f1_arm(arm, item, rows, excluded, ids):
    out = dict(n_rows=len(item["result"]["data"]), n_eligible=len(rows),
               exclusions=dict(Counter(excluded.values())), excluded_ids=excluded,
               kept=rate(v["kept"] for v in rows.values()), kl=quantiles(v["kl"] for v in rows.values()),
               delta_logp=quantiles(v["delta_logp"] for v in rows.values()),
               nearest_changed=rate(v["nearest_changed"] for v in rows.values()))
    if arm in FULL:
        out["accuracy_eligible"] = rate(v["correct"] for v in rows.values())
        out["digit_margin"] = quantiles(v["digit_margin"] for v in rows.values())
        out["stop"] = dict(Counter(r["stop"] for r in item["result"]["data"]))
    raw = item["result"]["data"]
    out["input"] = dict(norm_over_token_norm=quantiles(r["norm"] / r["token_norm"] for r in raw if r["eligible"]),
                        angle_to_token_deg=quantiles(math.degrees(r["angle"]) for r in raw if r["eligible"]))
    matches = Counter(v["match"] for v in rows.values() if v["match"])
    if matches:
        out["match"] = dict(matches)
    return out


def compare(table, x, y, ids, metrics):
    if x not in table or y not in table:
        return dict(missing=[a for a in (x, y) if a not in table])
    common = [i for i in ids if i in table[x] and i in table[y]]
    out = dict(n_common_eligible=len(common), excluded_ids=[i for i in ids if i not in common])
    for m in metrics:
        out[m] = paired({i: table[x][i][m] for i in common}, {i: table[y][i][m] for i in common}, common)
    return out


def core(table, ids):
    arms = ["A", E, F, G]
    if any(a not in table for a in arms):
        return dict(missing=[a for a in arms if a not in table])
    common = [i for i in ids if all(i in table[a] for a in arms)]
    exact = [i for i in common if table[G][i]["match"] == "token_position"]
    sets = dict(common_eligible=common, G_exact_token_id=exact,
                G_other_digit=[i for i in common if table[G][i]["match"] == "digit_position"])
    out = dict(sets={k: dict(n=len(v), ids=v) for k, v in sets.items()},
               excluded_from_common=[i for i in ids if i not in common])
    for name in ("common_eligible", "G_exact_token_id"):
        s = sets[name]
        res = dict(per_arm={a: dict(accuracy=rate(table[a][i]["correct"] for i in s),
                                    kept=rate(table[a][i]["kept"] for i in s),
                                    digit_margin_change_vs_A=quantiles(
                                        table[a][i]["digit_margin"] - table["A"][i]["digit_margin"] for i in s),
                                    kl=quantiles(table[a][i]["kl"] for i in s),
                                    delta_logp=quantiles(table[a][i]["delta_logp"] for i in s),
                                    nearest_changed=rate(table[a][i]["nearest_changed"] for i in s))
                            for a in arms})
        for x, y in ((E, F), (E, G), (F, G)):
            res[f"{x} - {y}"] = {m: paired({i: table[x][i][m] for i in s}, {i: table[y][i][m] for i in s}, s)
                                 for m in F1_METRICS}
        signs = {m: {y: sign(res[f"{E} - {y}"][m]["mean_diff"]) for y in (F, G)}
                 for m in ("correct", "kept", "digit_margin")}
        res["E_vs_F_and_G"] = dict(
            sign_of_mean_diff=signs,
            E_accuracy_higher_than_both=all(v == 1 for v in signs["correct"].values()),
            kept_same_direction_as_accuracy={y: same_direction(signs["kept"][y], signs["correct"][y])
                                             for y in (F, G)},
            margin_same_direction_as_accuracy={y: same_direction(signs["digit_margin"][y], signs["correct"][y])
                                               for y in (F, G)},
            same_direction_rule="'tie' when either mean difference is exactly 0, else sign equality",
            note="kept: higher = more preserved next-token top1; digit_margin difference equals the "
                 "difference of changes vs A on the same items")
        out[name] = res
    out["items"] = {i: {a: {m: table[a][i][m] for m in ("correct", "kept", "digit_margin", "nearest_changed")}
                        for a in arms} | dict(G_match=table[G][i]["match"]) for i in common}
    return out


def r_average(table, lam, ids):
    draws = [f"R:{lam}:{j}" for j in range(DRAWS)]
    if any(d not in table for d in draws):
        return None, dict(missing=[d for d in draws if d not in table])
    keep = [i for i in ids if all(i in table[d] for d in draws)]
    avg = {i: {m: sum(num(table[d][i][m]) for d in draws) / DRAWS for m in LOCAL_METRICS} for i in keep}
    return avg, dict(draws=DRAWS, n=len(keep), excluded_ids=[i for i in ids if i not in keep],
                     rule="per-item mean over the 4 draws; item kept only if eligible in all 4")


def local(table, ids):
    t = dict(table)
    info = {}
    for lam in LAMBDAS:
        avg, info[f"R:{lam}"] = r_average(table, lam, ids)
        if avg is not None:
            t[f"R:{lam}"] = avg
    named = [("R:0.25", "R:0.75"), ("N:0.5", "R:0.5"), ("A", "TokenRawNorm"), ("N:0.5", "S"), ("S", "R:0.5")]
    out = dict(R_averaging=info,
               note="A next-token kept/KL/Δlogp are identity by construction (f1.py: A has no reference "
                    "forward when not checking), so A - TokenRawNorm equals 1 - TokenRawNorm kept",
               contrasts={f"{x} - {y}": compare(t, x, y, ids, LOCAL_METRICS) for x, y in named})

    def summary(arm):
        if arm not in t:
            return dict(missing=True)
        rows = t[arm]
        return dict(n=len(rows), **{m: quantiles(num(v[m]) for v in rows.values()) for m in LOCAL_METRICS})

    out["lambda_grid"] = {k: {lam: summary(f"{k}:{lam}") for lam in LAMBDAS}
                          for k in ("N", "R")}
    out["lambda_grid"]["N"]["1"] = dict(summary("B"), arm="B (N(1) endpoint)")
    out["lambda_grid"]["N"]["0"] = out["lambda_grid"]["R"]["0"] = dict(summary("A"), arm="A (zero endpoint)")
    out["scale_grid"] = {
        "Token": {"0.5": summary("Token:0.5"), "1": dict(summary("A"), arm="A"), "2": summary("Token:2"),
                  "hidden_length": summary("TokenRawNorm")},
        "Native": {"0.5": summary("Native:0.5"), "1": dict(summary("B"), arm="B"), "2": summary("Native:2"),
                   "hidden_length": summary("NativeRawNorm")}}
    out["Soft"], out["Dot"], out["S"] = summary("Soft"), summary("Dot"), summary("S")
    return out, t


def raw_vs_fixed(table, ids):
    return {k: compare(table, f"{k}:0.25:raw", f"{k}:0.25:fixed", ids, LOCAL_METRICS) for k in "EFG"}


def first_digit(arms, table, ids):
    if "A" not in arms:
        return dict(missing="A")
    a = {r["example_id"]: r for r in arms["A"]["result"]["data"] if r["eligible"]}
    vals = {g: [] for g in GEOMETRY}
    for i in ids:
        if i in a:
            r = dict(a[i], theta_deg=math.degrees(a[i]["theta"]))
            for g in GEOMETRY:
                vals[g].append(r.get(g))
    out = dict(source="arm A eligible rows (event fields are shared across arms; checked below)",
               n=len(a), distributions={g: quantiles(v) for g, v in vals.items()},
               position=dict(Counter(str(r["position"]) for r in a.values())),
               token_id=dict(Counter(str(r["token_id"]) for r in a.values())))
    mismatch = {}
    for arm in FULL + LOCAL:
        if arm in arms and arm != "A":
            bad = [r["example_id"] for r in arms[arm]["result"]["data"] if r["example_id"] in a and
                   r.get("position") is not None and any(r.get(k) != a[r["example_id"]].get(k) for k in EVENT)]
            if bad:
                mismatch[arm] = bad
    out["event_field_mismatch_vs_A"] = mismatch
    if "B" in arms:
        b = [r for r in arms["B"]["result"]["data"] if r["eligible"]]
        out["cosine_nearest_to_hidden"] = dict(
            source="arm B input = ‖e‖unit(h), so its cosine-nearest embedding row is the nearest to h",
            differs_from_predicted_token=rate(r["nearest_id"] != r["token_id"] for r in b),
            nearest_cos=quantiles(r["nearest_cos"] for r in b),
            post_token_cos_of_predicted=quantiles(r["post_token_cos"] for r in b))
    return out


def geometry_note(arm):
    notes = []
    if arm.startswith("NR") or arm in ("Reverse", "Rotate", "Preserve2"):
        notes.append("repeat norm is recorded after rescaling to ‖Y‖ (f2.py:121-123), so it equals ‖Y‖ by construction")
    if arm == "Rotate":
        notes.append("geometry is recorded before the rotation (f2.py:129-132 vs 135-142), so it equals NR2's and "
                     "does not describe the rotated state")
    return dict(note=notes) if notes else {}


def f2(arms, correct, ids):
    out = dict(failure_rule="instability (0, non-finite, geometry error > 1e-5, position drift) -> pred None "
                            "-> incorrect; kept in all denominators", per_arm={}, named={}, cot_reference={})
    for arm in DEPTH:
        if arm not in arms:
            out["per_arm"][arm] = dict(missing=True)
            continue
        rows = arms[arm]["result"]["data"]
        ok = [r for r in rows if not r["instability"]]
        geo = [r["prompt_pass_norm_cos_relres"] for r in ok]
        layers = rows[0]["block_layers"]
        norms = [r["layer_norms_prompt_last_max_mean"] for r in ok]
        errs = {}
        for r in ok:
            for k, v in (r["max_errors"] or {}).items():
                errs[k] = max(errs.get(k, 0.), v)
        out["per_arm"][arm] = dict(
            n=len(rows), accuracy=rate(correct[arm][r["example_id"]] for r in rows),
            instability=sum(r["instability"] for r in rows), pred_none=sum(r["pred"] is None for r in rows),
            instability_ids=[r["example_id"] for r in rows if r["instability"]],
            secondary=arm in F2_SECONDARY, max_errors=errs,
            prompt_pass_geometry=dict(
                **geometry_note(arm),
                block_output_norm_last_prompt=quantiles(g[0][0] for g in geo),
                repeats={str(j): dict(norm=quantiles(g[j][0] for g in geo),
                                      cos_previous=quantiles(g[j][1] for g in geo),
                                      relative_change=quantiles(g[j][2] for g in geo))
                         for j in range(1, len(geo[0]) if geo else 1)}),
            block_layer_norms={f"{k // 8}:{layer}": dict(
                prompt_last=quantiles(n[k][0] for n in norms), max_over_tokens=quantiles(n[k][1] for n in norms),
                mean_over_tokens=quantiles(n[k][2] for n in norms)) for k, layer in enumerate(layers)},
            costs=arm_costs(arms[arm], F2_COSTS))
    for x, y in F2_NAMED:
        if x in correct and y in correct:
            out["named"][f"{x} - {y}"] = paired(correct[x], correct[y], ids)
    nr = [out["named"].get(f"NR2 - {y}", {}).get("mean_diff") for y in ("normal", "Rotate", "Pause16")]
    out["NR2_minus_normal_Rotate_Pause16_all_positive"] = None if None in nr else all(v > 0 for v in nr)
    if "A" in correct:
        out["cot_reference"] = dict(
            arm="F1 A (nonthinking/concise, first-digit path unchanged)",
            caveat="F2 arms use the thinking/base template with think_answer; this contrast includes "
                   "the template difference (PREREG 부록 A)",
            accuracy=rate(correct["A"][i] for i in ids if i in correct["A"]),
            contrasts={f"{arm} - A": paired(correct[arm], correct["A"], ids) for arm in DEPTH if arm in correct})
    return out


def q_alignment(arms):
    """q·d_own from cos(input, h) = (cos θ + a sin θ q·d_own)/sqrt(1+a²); raw differs from fixed only in length."""
    out = dict(formula="q·d_own = (input_post_cos·sqrt(1+a²) − cos θ)/(a·sin θ)",
               raw_note="raw input e + a‖e‖q has the same direction as fixed, so the same derivation holds",
               self_check="E (q = d_own) should give 1, H (q = −d_own) −1", arms={})
    for k in "EFGH":
        for mode in ("fixed", "raw"):
            arm = f"{k}:0.25:{mode}"
            if arm not in arms:
                continue
            a = float(arm.split(":")[1])
            vals = {}
            for r in arms[arm]["result"]["data"]:
                if r["eligible"]:
                    th = r["theta"]
                    vals[r["example_id"]] = (dict(match=r.get("match")),
                                             (r["input_post_cos"] * math.hypot(1, a) - math.cos(th)) / (a * math.sin(th)))
            res = dict(alpha=a, q_dot_d_own=quantiles(x for _, x in vals.values()))
            if k == "G":
                res["by_match"] = {m: quantiles(x for info, x in vals.values() if info["match"] == m)
                                   for m in ("token_position", "digit_position")}
                res["orthogonal_to_d_own_fraction"] = quantiles(math.sqrt(max(0., 1 - x * x)) for _, x in vals.values())
                res["orthogonal_to_d_own_fraction_by_match"] = {
                    m: quantiles(math.sqrt(max(0., 1 - x * x)) for info, x in vals.values() if info["match"] == m)
                    for m in ("token_position", "digit_position")}
            out["arms"][arm] = res
    return out


def analyze(root):
    protocol, arms, files, checks = load(root)
    records, checks_summary = check_records(arms, checks)
    ids = [r["example_id"] for r in protocol["rows"]]
    preds = {arm: {r["example_id"]: r["pred"] for r in arms[arm]["result"]["data"]}
             for arm in FULL + DEPTH if arm in arms}
    correct = score(protocol, preds)
    table, excluded = f1_tables(arms, correct)
    local_out, extended = local(table, ids)
    cmp = lambda x, y: compare(table, x, y, ids, F1_METRICS)
    out = dict(
        about=dict(prereg="pilot/PREREG_KO.md F1-A/B, F2, 해석 한계",
                   limits="exploratory n=%d; one item = %.2f%%p; no confirmatory, equivalence or "
                          "best-condition claims; G samples are not independent (shared donors/batch)"
                          % (len(ids), 100 / len(ids)) if ids else "no rows",
                   scoring=SCORING, input_sha256=files, run_sha256_of_protocol=files["protocol.json"],
                   protocol_revision=protocol.get("revision"), protocol_versions=protocol.get("versions"),
                   protocol_versions_label="host that froze protocol.json, not the run",
                   runtime_versions=runtime_versions(records),
                   runtime_versions_label="run runtime, from the structure record(s) per device"),
        coverage=coverage(protocol, arms, ids),
        structure=records.get("structure"),
        gates={g: records[g] for g in ("gate1", "gate2") if g in records},
        checks_summary=checks_summary,
        F1=dict(
            per_arm={a: f1_arm(a, arms[a], table[a], excluded[a], ids) for a in FULL + LOCAL if a in table},
            per_arm_note=dict(
                rule="per_arm denominators are each arm's own eligible rows (unpaired); only core_EFG is "
                     "paired on the common eligible set",
                reduced_denominators={a: dict(n_eligible=len(table[a]), n_rows=len(arms[a]["result"]["data"]),
                                              exclusions=dict(Counter(excluded[a].values())))
                                      for a in FULL + LOCAL if a in table and excluded[a]}),
            accuracy_note="local arms stop after the next-token readout: pred/digit_margin are None by design",
            core_EFG=core(table, ids),
            H={f"{H} - {E}": cmp(H, E), f"{H} - A": cmp(H, "A")},
            BCD_vs_A={f"{x} - A": cmp(x, "A") for x in ("B", "C", "D")},
            raw_vs_fixed=raw_vs_fixed(table, ids),
            local=local_out,
            first_digit_geometry=first_digit(arms, table, ids),
            costs={a: arm_costs(arms[a], F1_COSTS) for a in FULL + LOCAL if a in arms}))
    if any(a in arms for a in DEPTH):
        out["F2"] = f2(arms, correct, ids)
    if "bank" in arms:
        bank = arms["bank"]["result"]["data"]
        out["F1"]["S_bank"] = dict(n=len(bank), token_id=dict(Counter(str(r["token_id"]) for r in bank)),
                                   position=dict(Counter(str(r["position"]) for r in bank)),
                                   role="dev 0:16 donor bank for S only; not evaluation rows")
    out["post_hoc"] = dict(
        label="POST HOC, not named in PREREG; descriptive only",
        token_minus_native_same_scale={f"Token:{s} - Native:{s}": compare(extended, f"Token:{s}", f"Native:{s}",
                                                                          ids, LOCAL_METRICS)
                                       for s in ("0.5", "2")} | {
            "A - B": compare(extended, "A", "B", ids, LOCAL_METRICS),
            "TokenRawNorm - NativeRawNorm": compare(extended, "TokenRawNorm", "NativeRawNorm", ids, LOCAL_METRICS)},
        q_alignment=q_alignment(arms),
        first_digit_position_by_arm={a: dict(Counter(str(r.get("position")) for r in arms[a]["result"]["data"]))
                                     for a in FULL + LOCAL if a in arms},
        F2_depth_series={f"{x} - {y}": paired(correct[x], correct[y], ids)
                         for x, y in (("PL1", "normal"), ("PL4", "PL2"), ("NR4", "NR2"))
                         if x in correct and y in correct})
    if "items" in out["F1"]["core_EFG"]:
        out["F1"]["core_EFG"]["caveats"] = core_caveats(out["F1"]["core_EFG"], out["post_hoc"]["q_alignment"])
    return out


def main(argv):
    root, dest = map(Path, argv)
    text = json.dumps(analyze(root), indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    main(sys.argv[1:])
