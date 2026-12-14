"""Pool original trace and chronological inventory receipts, once per chain.

These counts do not alter the policy, compute an alternate answer, or assume
that a recorded subexpression is independently known as an executable object.
"""
from collections import Counter

ENDPOINTS = ("vector", "transported", "assembled", "interior", "unique",
             "third", "rebuilt", "carried")
AUX = ("assigned", "declared_new", "both_absent", "immediate", "transform",
       "old_vector", "old_admitted", "guard_only", "recombined", "missing_any",
       "unattributed", "x_whole_only", "assembly_echo", "all_abstained",
       "partial_wrong", "all_wrong", "paid_extension", "forecast_extension",
       "later_episode", "next_episode", "later_review", "near_end", "pieces",
       "fresh_positions", "mixed_positions", "nested_copies",
       "transform_w1", "transform_w3", "transform_w5", "transform_w7",
       "assembly_w1", "assembly_w3", "assembly_w5", "assembly_w7",
       "both_assembled", "both_transformed", "both_third")


def _id(x, limit):
    assert x is None or (type(x) is int and 0 <= x < limit)
    return x


def _event(record, trace, test, end):
    lot = record["lot"]
    assert lot in {"A", "C"} and lot == trace["lot"] == test["lot"]
    slot = record["slot"]
    assert slot == trace["slot"] == test["slot"]
    pri, sec = record["primary"], record["secondary"]
    x, y, z = trace["x"], trace["y"], trace["z"]
    assert pri["pair"][1] == x < y < z
    assert y == pri["answer"] == sec["pair"][1] == test["y"]
    assert z == sec["answer"] == test["z"]
    assert record["transform"] and sec["occurrences"] == 0
    assert sec["proper"] and not sec["whole"]
    vec = _id(test["together"], y)
    admitted = _id(test["accepted"], y)
    if admitted is not None:
        assert vec is not None and vec <= admitted
    if trace["guard"] is None:
        assert admitted == vec
    later = {tuple(e["at"]): e for e in record["later"]}
    assert len(later) == len(record["later"])
    positions, unknown, unplaced, mixed, inner = [], [], [], [], []
    forecast, handed, deeper, crossed, reviewed = [], [], [], [], []
    taken = set()
    for i, (piece, old) in enumerate(zip(trace["pieces"], test["pieces"], strict=True)):
        take = tuple(piece["take"])
        give = tuple(piece["give"])
        assert take and give and give not in positions
        positions.append(give)
        taken.add(take)
        assert all(type(piece[k]) is bool for k in ("made", "uses", "proper"))
        assert not piece["proper"] or piece["uses"]
        before = _id(old["old"], y)
        same = _id(old["same"], y)
        if same is not None:
            assert before is not None and before <= same
        else:
            unplaced.append(i)
            assert vec is None
        if vec is not None:
            assert same <= vec
        if before is None:
            unknown.append(i)
            if piece["made"] and piece["uses"]:
                mixed.append(i)
                if piece["proper"]:
                    inner.append(i)
        for j, (th, historical) in enumerate(zip(piece["thirds"], old["thirds"], strict=True)):
            _id(historical, z)
            at = tuple(th["at"])
            child = later[at]
            p = tuple(th["take"])
            assert p and th["give"] and give[:len(p)] == p
            assert (len(p) < len(give)) is th["built"]
            assert list(at[:2]) > slot and slot[0] <= at[0] <= end
            assert child["extension"] and child["fresh"] and not child["occurrences"]
            assert child["row"] == th["row"] > sec["row"]
            assert child["pair"] == [th["head"], z] and child["answer"] == th["w"] > z
            ref = [i, j]
            forecast.append(ref)
            if i in mixed:
                handed.append(ref)
                if th["built"] and historical is None:
                    deeper.append(ref)
                if at[0] > slot[0]:
                    crossed.append(ref)
                if at[0] > record["cut"] + 4:
                    reviewed.append(ref)
    assert len(taken) == sec["proper"] and positions
    if len(taken) == 1:
        assert bool(unplaced) == (vec is None)
    states = Counter(record["controls"].values())
    assert set(states) <= {"hit", "miss", "abstain"} and sum(states.values()) == 3
    assert record["contrast"] is (states["hit"] == 0)
    width = str(record["width"])
    assert width in ("1", "3", "5", "7")
    near = slot[0] == end
    first_next = any(trace["pieces"][i]["thirds"][j]["at"][:2] ==
                     [slot[0], slot[1] + 1] for i, j in handed)
    a = bool(mixed)
    contrast = a and not states["hit"] and states["miss"] > 0
    flags = dict(vector=vec is None, transported=bool(unplaced) and not unknown,
                 assembled=a, interior=bool(inner), unique=contrast,
                 third=bool(handed), rebuilt=bool(deeper), carried=bool(crossed))
    extra = dict(transform=True, old_vector=vec is not None, old_admitted=admitted is not None,
                 guard_only=vec is not None and admitted is None,
                 recombined=vec is None and not unplaced, missing_any=bool(unknown),
                 unattributed=bool(unknown) and not a, x_whole_only=a and not inner,
                 assembly_echo=a and bool(states["hit"]), all_abstained=a and states["abstain"] == 3,
                 partial_wrong=contrast and states["miss"] < 3, all_wrong=a and states["miss"] == 3,
                 paid_extension=a and bool(record["extension"]), forecast_extension=bool(forecast),
                 later_episode=a and not first_next and bool(handed), next_episode=first_next,
                 later_review=bool(reviewed), near_end=a and near, pieces=len(positions),
                 fresh_positions=len(unknown), mixed_positions=len(mixed), nested_copies=len(handed),
                 both_assembled=a and record["both_absent"], both_transformed=record["both_absent"],
                 both_third=bool(handed) and record["both_absent"])
    extra["assembly_w" + width] = a
    extra["transform_w" + width] = True
    assert all(type(v) is bool for v in flags.values())
    assert set(flags) == set(ENDPOINTS) and not (set(extra) - set(AUX))
    assert not a or vec is None
    return dict(slot=slot, lot=lot, y=y, z=z, missing=unknown, unplaced=unplaced,
                mixed=mixed, interior=inner, forecast=forecast, receipts=handed, rebuilt=deeper,
                crossed=crossed, reviewed=reviewed, flags=flags, extra=extra)


def count(texture, trace_result, inventory_result, end):
    records, groups = [], {}
    for lot in ("A", "C"):
        fields = texture["groups"][lot]
        group = groups[lot] = dict.fromkeys((*ENDPOINTS, *AUX), 0)
        group.update(assigned=fields["n"], declared_new=fields["declared_new"],
                     both_absent=fields["both_absent"], immediate=fields["immediate"])
    eligible = (row for row in texture["records"] if row["transform"])
    for args in zip(eligible, trace_result["records"], inventory_result["records"], strict=True):
        ev = _event(*args, end)
        assert not records or ev["slot"] > records[-1]["slot"]
        records.append(ev)
        for k, v in {**ev["flags"], **ev["extra"]}.items():
            groups[ev["lot"]][k] += int(v)
    for lot, g in groups.items():
        assert g["transform"] == texture["groups"][lot]["transform"]
        assert g["transform"] == g["vector"] + g["old_vector"]
        assert g["old_vector"] == g["old_admitted"] + g["guard_only"]
        assert g["vector"] == g["transported"] + g["recombined"] + g["missing_any"]
        assert g["missing_any"] == g["assembled"] + g["unattributed"]
        assert g["assembled"] == g["interior"] + g["x_whole_only"]
        assert g["assembled"] == g["unique"] + g["assembly_echo"] + g["all_abstained"]
        assert g["unique"] == g["partial_wrong"] + g["all_wrong"]
        assert g["assembled"] >= g["paid_extension"] >= g["third"] >= g["rebuilt"]
        assert g["third"] >= g["carried"] >= g["later_review"]
        assert g["third"] == g["next_episode"] + g["later_episode"]
        assert g["forecast_extension"] >= g["third"]
    return dict(groups=groups, records=records, counts={k: groups["A"][k] for k in ENDPOINTS})
