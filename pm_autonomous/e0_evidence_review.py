"""Independent recomputation from the sealed synthetic E0 transcript."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import process_time_ns


ARMS = "ABCDEF"
ORDER = ("observation", "internal_diagnosis", "question_generated", "question_delivered",
         "action", "environment_reply")
MARGIN = .0025


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def action_for(arm, packet, obs, preds, state):
    if packet["effective"]:
        return packet["effective"]["interventions"][0]
    if arm == "E":
        return packet["draw"]
    if arm == "F":
        errors = []
        for a, predicted in enumerate(preds):
            recent = [(x, y) for x, action, y in state["samples"] if action == a][-8:]
            errors.append(mean(mean((y[j] - x[j] - predicted[j] + obs[j])**2
                                    for j in range(len(obs))) for x, y in recent) if recent else 0)
        return max(range(len(preds)), key=lambda a: (errors[a], -a))
    return max(range(len(preds)), key=lambda a: (sum((p - x)**2 for p, x in zip(preds[a], obs)), -a))


def score_rows(rows, rule, common, channel):
    a, t, sensor = rule["action"], rule["target"], rule["sensor"]
    state_allowed = {**common, "knowledge": {**common["knowledge"], f"{a}:{t}": rule}}
    effects, sides, changed = [], set(), 0
    for row in rows:
        public = row["observation"]
        side = int(public[sensor] >= rule["cut"])
        sides.add(side)
        for access, state in (("deny", common), ("allow", state_allowed)):
            result = row[access]
            require(row[f"{access}_state_sha256"] == digest(state), "access changed unrelated Core state")
            call = {"command": "reuse_action", "obs": public}
            require((digest(call), digest(result)) in channel, "reuse bypassed actual Core")
            expected = action_for("B", {"effective": None}, public, result["predictions"]["routed"], state)
            require(result["action"] == expected, "reuse action mismatch")
        on, off = [row[access]["predictions"]["routed"][a][t] for access in ("allow", "deny")]
        require(on == public[t] + rule["delta"][side] and
                all(x == y for i, (left, right) in enumerate(zip(row["allow"]["predictions"]["routed"],
                                                                row["deny"]["predictions"]["routed"]))
                    for j, (x, y) in enumerate(zip(left, right)) if (i, j) != (a, t)),
                "rule access changed unrelated predictions")
        effects.append((off - row["truth"][t])**2 - (on - row["truth"][t])**2)
        changed += row["allow"]["action"] != row["deny"]["action"]
    return {"mean_squared_error_gain": mean(effects), "effects": effects, "sides": sorted(sides),
            "action_changed_pairs": changed, "pairs": len(rows)}


def append(events, kind, payload):
    return {"episode_id": events[0]["episode_id"], "step": len(events), "event_type": kind,
            "payload_digest": digest(payload), "parent_digest": digest(events[-1]), "payload": payload}


def review(m):
    shapes = {"init": {"width", "actions"}, "prepare": {"obs", "step"},
              "decide": {"obs", "step", "policy", "draw"}, "observe": {"obs"}, "checkpoint": set(),
              "restore": {"checkpoint"}, "act": {"policy", "draw", "effective"}, "reuse_action": {"obs"}}
    common = m["pre_state"]
    restored = {digest(common)}
    for events in m["episodes"].values():
        if len(events) == 7:
            rule = events[-1]["payload"]["candidate"]["rule"]
            restored.add(digest({**common, "knowledge": {**common["knowledge"],
                                                         f"{rule['action']}:{rule['target']}": rule}}))
    public_observations = {digest([0] * 6)}
    for original, _, after in m["warmup_transitions"]:
        public_observations.update((digest(original), digest(after)))
    for events in m["episodes"].values():
        public_observations.update((digest(events[0]["payload"]["public"]), digest(events[5]["payload"]["public"])))
    for row in m["qualification_inputs"]:
        public_observations.update(digest(pair["observation"]) for pair in row["heldout"] + row["reuse_pairs"])
    public_observations.update(digest(row["public"]) for row in m["checks"]["noise"])
    channel = set()
    for row in m["core_channel"]:
        packet = m["core_ingress"][row["input_sha256"]]
        require(digest(packet) == row["input_sha256"] and set(packet) == shapes[packet["command"]] | {"command"},
                "unbound or foreign Core input")
        if packet["command"] == "restore":
            require(digest(packet["checkpoint"]) in restored and
                    packet["checkpoint"]["samples"] == m["warmup_transitions"], "restore introduced foreign data")
        if "obs" in packet:
            require(digest(packet["obs"]) in public_observations, "unregistered observation on Core wire")
        channel.add((row["input_sha256"], row["output_sha256"]))
    require(len(m["episodes"]) == 8 * len(ARMS), "unexpected denominator")
    actions, codes = {}, {}
    for start in range(8):
        reference = m["episodes"][f"{start}-A"]
        for arm in ARMS:
            key = f"{start}-{arm}"
            events = m["episodes"][key]
            order = tuple(e["event_type"] for e in events)
            require(order in (ORDER, ORDER + ("rule_candidate",)), "lineage order")
            for index, event in enumerate(events):
                require(event["episode_id"] == key and event["step"] == index and
                        digest(event["payload"]) == event["payload_digest"] and
                        event["parent_digest"] == (digest(events[index - 1]) if index else None), "trace hash")
            require(events[0]["payload"] == reference[0]["payload"] and events[1]["payload"] == reference[1]["payload"]
                    and events[2]["payload"] == reference[2]["payload"], "A-F preconditions differ")
            obs, diag, generation, delivery, decision, reply = [e["payload"] for e in events[:6]]
            question = generation["selected"]
            require(question and generation["generation_status"] == "GENERATED" and question in generation["questions"]
                    and question["source"] == "PROTOMIND_CORE_GENERATED" and question["observation"] == obs["public"]
                    and question["state_sha256"] == diag["state_sha256"] == digest(common)
                    and question["generated_at"] == 120 + start, "Core generation provenance")
            packet = delivery["policy_input"]
            effective = packet["effective"]
            require(packet["draw"] == obs["draw"] and packet["policy"] == arm, "stream drift")
            if arm == "A":
                require(effective == question and delivery["source"] == question["source"], "A delivery")
            elif arm == "C":
                require(set(effective) == set(question) and effective["source"] == "SUBSTITUTED_CONTROL"
                        and effective["interventions"] != question["interventions"], "C substitution")
            elif arm == "D":
                require(effective["source"] == "EXTERNAL_FIXED_CONTROL"
                        and effective not in generation["questions"], "external question provenance")
            else:
                require(effective is None and delivery["source"] == "NONE", "empty delivery")
            require(decision["effective"] == effective and decision["policy_input_sha256"] == digest(packet)
                    and (digest({"command": "act", **packet}), digest(decision)) in channel, "policy did not consume packet")
            require((digest({"command": "prepare", "obs": obs["public"], "step": 120 + start}),
                     digest({**diag, **generation})) in channel, "generation did not come from Core")
            action = action_for(arm, packet, obs["public"], diag["predictions"]["routed"], common)
            require(action == decision["action"] and action in obs["actions"] and obs["action_budget"] == 1, "action")
            require(reply["core_update"]["observation"] == reply["public"] and
                    (digest({"command": "observe", "obs": reply["public"]}), digest(reply["core_update"])) in channel,
                    "transition not consumed by learner")
            actions[key] = action
            if len(events) == 7:
                candidate = events[-1]["payload"]
                comparison = candidate["comparison"]
                rule = candidate["candidate"]["rule"]
                t = rule["target"]
                pooled, conditional = candidate["candidate"]["predictions"]
                actual = reply["public"][t]
                require(rule["action"] == action and candidate["candidate"] in diag["candidates"] and
                        comparison in reply["core_update"]["comparisons"] and
                        comparison["effect"] == (actual - pooled)**2 - (actual - conditional)**2, "candidate not linked")
                codes[key] = candidate

    reviews, qualified = {}, Counter()
    require(set(codes) == {q["episode"] for q in m["qualification_inputs"]} and
            len(codes) == len(m["qualification_inputs"]), "missing or duplicate scoring")
    for row in m["qualification_inputs"]:
        episode = row["episode"]
        events = m["episodes"][episode].copy()
        candidate = codes[episode]["candidate"]
        rule = candidate["rule"]
        require(digest(rule) == codes[episode]["rule_sha256"] and digest(candidate) == row["rule_candidate_digest"],
                "qualification candidate mismatch")
        heldout, pair = row["heldout"], row["reuse_pairs"]
        require(len(heldout) == len(pair) == 6 and
                len({r["state"] for r in heldout + pair}) == 12, "heldout and reuse overlap")
        verification = score_rows(heldout, rule, common, channel)
        verified = (verification["sides"] == [0, 1] and verification["mean_squared_error_gain"] > MARGIN
                    and codes[episode]["comparison"]["effect"] > MARGIN)
        events.append(append(events, "heldout_verification", {
            "rule_sha256": digest(rule), "raw_inputs_sha256": digest(heldout), "independent_evaluator": True,
            "criterion": {"minimum_mean_gain": MARGIN, "both_sides": True, "positive_formation_comparison": True},
            "score": verification, "verified": verified}))
        if verified:
            reuse = score_rows(pair, rule, common, channel)
            events.append(append(events, "rule_reuse", {
                "rule_sha256": digest(rule), "raw_inputs_sha256": digest(pair), "paired_result": reuse}))
            if reuse["mean_squared_error_gain"] > MARGIN:
                qualified[episode[-1]] += 1
        reviews[episode] = events[7:]
    abandonment = m["checks"]["abandonment"]
    r1, r2 = [entry["selected"] for entry in m["checks"]["repeat"]]
    n1, n2 = m["checks"]["noise"]
    require(not abandonment["questions"] and abandonment["generation_status"] == "ABANDONED_NO_CANDIDATE"
            and r1["id"] != r2["id"] and r1["rule"] == r2["rule"] and n1["public"] != n2["public"]
            and n1["env"] == n2["env"] and n1["draft"]["state_sha256"] == n2["draft"]["state_sha256"],
            "abandonment, repeat or noise control drift")
    counts = {arm: sum(actions[f"{i}-A"] != actions[f"{i}-{arm}"] for i in range(8)) for arm in "BCDEF"}
    return {"verdict": "NEEDS_MORE_EVIDENCE", "scientific_promotion": False,
            "reason": "fixed synthetic engineering inputs; a matched non-question control can reproduce the effect",
            "paired_observations": 8, "action_difference_from_A": counts,
            "qualified_counts": {arm: qualified[arm] for arm in ARMS},
            "noise_control": {"action_changed": n1["action"]["action"] != n2["action"]["action"],
                              "diagnosis_changed": n1["draft"]["predictions"] != n2["draft"]["predictions"]},
            "core_packets": len(m["core_channel"]), "qualification_events": reviews,
            "measure_sha256": digest(m)}


if __name__ == "__main__":
    if json.loads(sys.stdin.readline()) != {"command": "review"}:
        raise SystemExit(2)
    fixture = json.loads(Path("/custody/input.json").read_bytes())
    result = review(fixture["result"])
    print(json.dumps({"result": result, "cpu_ns": process_time_ns()}, allow_nan=False), flush=True)
