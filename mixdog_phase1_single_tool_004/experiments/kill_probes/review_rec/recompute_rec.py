import hashlib, json, math, pathlib, statistics, sys, collections

P = pathlib.Path(r"C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo\mixdog_phase1_single_tool_004\experiments\kill_probes")
G, B, L, F, D, I, S = "G-GEN@48", "G@16", "L-REC", "L-REC-FIXED", "CTRL-DIFF", "CTRL-IND", "CTRL-SAME"
STRUCT_ARMS = {G, B, L, F, D, I, S}
NULL_ARMS = {G, B, L}


def strict(c):
    raise ValueError("non-finite constant " + c)


def kq(n):
    best = None
    for k in range(1, n // 2 + 1):
        if 2 * sum(math.comb(n, j) for j in range(k)) / 2 ** n <= 0.05:
            best = k
    return best


def lg(e, z):
    return math.log2(min(2.0, max(1e-3, e / z)))


def analyse(fname, base):
    x = json.loads((P / fname).read_bytes(), parse_constant=strict)
    print("==", fname, "keys", sorted(x))
    assert x["complete"] is True and x["mode"] == "main" and x["base"] == base, (x["complete"], x["mode"], x["base"])
    rs = x["records"]
    assert len(rs) == 40
    st, nu = rs[:24], rs[24:]
    phys = aux = nerr = 0
    for j, r in enumerate(rs):
        isS = j < 24
        arms = STRUCT_ARMS if isS else NULL_ARMS
        exp_id = base + j if isS else base + 552 + 22 * (j - 24)
        assert r["kind"] == ("structured" if isS else "null") and r["id"] == exp_id, (j, r["kind"], r["id"])
        assert len(r["tasks"]) == 16
        if isS:
            lo, hi = base + 24 + 16 * j, base + 24 + 16 * j + 15
            did, dfam = r["diff"]
            sid, sfam = r["same"]
            assert lo <= did <= hi and lo <= sid <= hi and did != sid, (j, r["diff"], r["same"])
            assert dfam != r["family"] and sfam == r["family"], (j, r["family"], r["diff"], r["same"])
            assert len(r["ind_families"]) == 6
        else:
            assert len(r["source_families"]) == 22
        exp_ledger = {a: (768 if a == G else 256 if a == B else 640) for a in arms}
        assert r["ledger"] == exp_ledger, (j, r["ledger"])
        assert r["physical_focal"] == 1152, (j, r["physical_focal"])
        assert r["aux_queries"] == (3 * 384 if isS else 0), (j, r["aux_queries"])
        phys += r["physical_focal"]
        aux += r["aux_queries"]
        for t in r["tasks"]:
            assert set(t["err"]) == arms, (j, sorted(t["err"]))
            assert t["std"] >= 0.05 and math.isfinite(t["std"])
            for v in t["err"].values():
                assert math.isfinite(v) and v >= 0
            nerr += len(arms)
    auxs = collections.Counter(r["aux_queries"] for r in rs)
    print("records ok; physical_focal", phys, "aux", aux, "aux per record", dict(auxs), "errors", nerr)
    print("queries block", x["queries"])
    specs = [("NI", L, G, st), ("TRIV", B, G, st), ("D", L, D, st), ("I", L, I, st), ("S", L, S, st), ("NH", L, B, nu),
             ("NULL_vs_G48", L, G, nu), ("FIX", L, F, st), ("REC_vs_G16", L, B, st)]
    specs += [(nm + "_vs_" + bn, aa, bb, st) for nm, aa in (("DIFF", D), ("IND", I), ("SAME", S)) for bn, bb in (("G48", G), ("G16", B))]
    out, lifes, maxdiff = {}, {}, 0.0
    for name, a, b, grp in specs:
        per = [[lg(t["err"][b], t["std"]) - lg(t["err"][a], t["std"]) for t in r["tasks"]] for r in grp]
        lm = [math.fsum(row) / 16 for row in per]
        v = sorted(lm)
        n = len(v)
        k = kq(n)
        trip = (statistics.median(v), v[k - 1], v[n - k])
        out[name] = trip
        lifes[name] = (lm, per)
        rep = x["summary"]["stats"][name]
        maxdiff = max(maxdiff, abs(rep["med"] - trip[0]), abs(rep["ci_lo"] - trip[1]), abs(rep["ci_hi"] - trip[2]))
        if "contrasts" in x["summary"] and name in x["summary"]["contrasts"]:
            maxdiff = max(maxdiff, max(abs(p - q) for p, q in zip(lm, x["summary"]["contrasts"][name])))
        zeros = sum(1 for z in lm if z == 0.0)
        print(f"{name:12s} n={n} k={k} med={trip[0]:+.6f} ci=[{trip[1]:+.6f}, {trip[2]:+.6f}] exact_zero_lifetimes={zeros}")
    print("max |recomputed - harness summary| =", maxdiff)
    harm_s = sum(d <= -2 for row in lifes["NI"][1] for d in row)
    harm_n = sum(d <= -0.5 for row in lifes["NH"][1] for d in row)
    print("harm structured", harm_s, "/384; harm null", harm_n, "/256")
    ni, tr, dd, ii, nh = (out[k] for k in ("NI", "TRIV", "D", "I", "NH"))
    nD = len(lifes["D"][0])
    not_id = tr[1] > -0.5
    P_ = {"P1": ni[1] > -0.5, "P2": tr[2] < -0.5, "P3": nD >= 18 and dd[0] >= 0.5 and dd[1] > 0,
          "P4": ii[0] >= 0.5 and ii[1] > 0, "P5": nh[0] >= -0.1 and nh[1] >= -0.25, "P6": harm_s <= 57, "P7": harm_n <= 38}
    K_ = {"K1": ni[2] < -0.5, "K2": nD >= 18 and dd[2] <= 0.1, "K3": ii[2] <= 0.1, "K4": nh[2] <= -0.25}
    verdict = "NOT_IDENTIFIED" if not_id else "PASS" if all(P_.values()) else "KILL" if any(K_.values()) else "INCONCLUSIVE"
    print("NOT_IDENTIFIED", not_id, P_, K_, "=> recomputed verdict", verdict)
    s_ = out["S"]
    print("specificity subclaim", len(lifes["S"][0]) >= 18 and s_[1] > 0 and s_[0] >= 0.25)
    fam = [r["family"] for r in st]
    print("family counts", dict(collections.Counter(fam)))
    allfloor = []
    for r in st:
        if all(lg(t["err"][a], t["std"]) == math.log2(1e-3) for t in r["tasks"] for a in STRUCT_ARMS):
            allfloor.append((r["id"], r["family"]))
    print("all-arms-all-tasks-at-floor lifetimes", len(allfloor), allfloor)
    g16floor = collections.Counter()
    for r in st:
        c = sum(t["err"][B] / t["std"] <= 1e-3 for t in r["tasks"])
        g16floor[r["family"]] += c
    print("G@16 tasks at floor by family", dict(g16floor))
    fammed = collections.defaultdict(dict)
    for name in ("NI", "TRIV", "D", "I", "S"):
        for r, z in zip(st, lifes[name][0]):
            fammed[r["family"]].setdefault(name, []).append(z)
    for f_, d_ in sorted(fammed.items()):
        print("family", f_, {k: (round(min(v), 3), round(statistics.median(v), 3), round(max(v), 3)) for k, v in d_.items()})
    return x, out, lifes


def main():
    names = {
        "kill_rec_query_recovery.py": "e854ef26b1deb54248881fd0d287e54e57c989c77b11a5c17ac2b0e803871544",
        "kill_rep_response_bank.py": "2a1abdf877bcf2918c520740f045426361562fd38a5823c6433b674a0fddda11",
        "blind_tool_worlds_d.py": "180daa068d67d786ead4dd2176b4c3b6fe9980379d71251838e050bb7ab911b4",
        "blind_tool_worlds_d_rationale.md": "e6928138cc63e6835a32bde13cf27f591f45bc700b85e5a0b2700b38633fa573",
        "kill_rec_main_raw.json": "eecc11dd79bfacd7d07afe6bf11cc760ae05e0d22197c4178f64f7de056e63a2",
        "kill_rec_main_output.txt": "1d0c08740c7a31ea2d5e62554e3e6af9bdea3866615b530fc765ff8dc4a8586b",
        "kill_rec_main_2406000_raw.json": "48996ebdfc28531ef3f12bb41f9ee1ea34747de3e1acea7308a7d0319e0b0aa3",
        "kill_rec_main_2406000_output.txt": "a00c2a5a22a1d2736437b84260fb7a5515d6f5325c70055604ae18034d8c2e8d",
    }
    for n, d in names.items():
        print("sha256", n, hashlib.sha256((P / n).read_bytes()).hexdigest() == d)
    print("k(24)", kq(24), "k(16)", kq(16), "k(18)", kq(18))
    analyse("kill_rec_main_raw.json", 2407000)
    analyse("kill_rec_main_2406000_raw.json", 2406000)
    pz = sum(math.comb(24, j) * 0.25 ** j * 0.75 ** (24 - j) for j in range(7))
    print("Binomial(24, 1/4): P(at most 6 trivial lifetimes) =", round(pz, 4), "P(>=7) =", round(1 - pz, 4))


main()
