"""Autonomous candidate trials, independent certification and functional witness audit."""
from __future__ import annotations

import copy
import json
import sys
import time

import torch

from core_sfk import Child
from run_sfk import REPO, STUDY, byte_hash, prepared, scores, sensory_loss, sha256_file
from world_sfk import DELAY, INTEGRATOR, MIXED, NULL, READ, STEPS, batch, paired_intervention, seed
from envs_v26_krc import collect_batch_episodes

sys.path.insert(0, str(REPO / "research/omega_v29_kro_neon/src"))
from world_kro import experience as kro_experience

CONTRACT = json.loads((STUDY / "LIFECYCLE_CONTRACT.json").read_text(encoding="utf-8"))
LENGTH = CONTRACT["length_blocks"]
NATIVE_FAMILIES = (DELAY, INTEGRATOR, MIXED, NULL)
LEGACY_FAMILIES = ("K1_recursive_chain_matched", "K1X_related", "E3_counterexample_local", "K1X_null")
ARMS = ("Continue", "Reset", "NoTrial", "FunctionContinue")


def life_jobs():
    return [(f, root) for families, key in ((NATIVE_FAMILIES, "new_families"), (LEGACY_FAMILIES, "legacy_families"))
            for f in families for root in CONTRACT["roots"][key]]


def experience(family, root, stream, block, size, context=None):
    if family in NATIVE_FAMILIES:
        domain = context or ("changed" if family in (DELAY, INTEGRATOR) and block >= 24 else "target")
        return prepared(batch(family, root, stream, block, size, domain))
    if family == "E3_counterexample_local":
        item = collect_batch_episodes(family, root, stream, block, n_episodes=size, steps=STEPS, eval_context=context)
        return prepared((item["obs"], item["act"]))
    item = kro_experience(family, root, stream, block, episodes=size, steps=STEPS, context=context)
    return prepared(tuple(torch.as_tensor(item[k], dtype=torch.float32) for k in ("obs","act")))


def out(model, item):
    return model(item[0], item[1], trace=item[2])


def update_residual(model, opt, item, background, epochs, mask=None):
    for _ in range(epochs):
        opt.zero_grad()
        pred = out(model, item)
        if mask is not None:
            pred = pred * mask.unsqueeze(-1)
        sensory_loss(background + pred, item[0][:, 1:], item[1]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()


def increment(base, addition, item, mask=None):
    target = item[0][:, 1:]
    if mask is not None:
        if not bool(mask.any()):
            return 0.0
        weight = 1 + 3 * (item[1][..., 2][mask].abs() > 0.80).float()
        delta = ((base-target).square() - (base+addition-target).square())[mask].mean(dim=-1)
        return float((delta * weight).mean())
    return float(sensory_loss(base, target, item[1])-sensory_loss(base+addition, target, item[1]))


def sign_mask(item, option):
    axis, sign = option
    return item[1][..., axis] * sign > 0


@torch.no_grad()
def predict(base, archive, item):
    return out(base, item) + sum(out(rev["model"], item) for rev in archive)


def check_witness(record):
    result = out(record["model"], record["witness"])
    return byte_hash([result]) == record["witness_hash"]


def correction_diagnostic(kind, root, block, current, archive, tr, formerly, changed, option, intervention=None):
    with torch.no_grad():
        origin = predict(current, archive, tr)
    model = Child(kind, seed("local_correction", root, block))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.009)
    scope = sign_mask(tr, option)
    update_residual(model, optimizer, tr, origin, 8, scope)
    result = []
    with torch.no_grad():
        for ctx, item in (("earlier_context", formerly), ("later_context", changed)):
            original = predict(current, archive, item)
            mask = sign_mask(item, option)
            effect = out(model, item) * mask.unsqueeze(-1)
            result.append({"dataset": ctx, "squared_gain_in_scope": increment(original, effect, item, mask),
                           "squared_gain_outside_scope": increment(original, effect, item, ~mask),
                           "unchanged_outside": bool(torch.equal(original[~mask], (original + effect)[~mask]))})
    paired = None
    if intervention is not None:
        lo, hi, effect = intervention
        with torch.no_grad():
            l, h = predict(current, archive, lo), predict(current, archive, hi)
            dl = out(model, lo) * sign_mask(lo, option).unsqueeze(-1)
            dh = out(model, hi) * sign_mask(hi, option).unsqueeze(-1)
            t = READ[0]
            before = (h-l)[:, t]
            after = (h+dh-l-dl)[:, t]
            paired = {"before": float((before-effect).square().mean()), "after": float((after-effect).square().mean())}
    return {"chosen_mask": option, "process_evidence_block": block, "heldout": result, "intervention": paired,
            "parameter_sha256": byte_hash(model.state_dict().values()), "parameters": model.state_dict()}


def run_life(family, root, arm, train, select, val, formerly, changed, intervention):
    stateful = arm != "FunctionContinue"
    kind = "state" if stateful else "trace"
    base = Child("state", seed("life_base", root))
    base_opt = torch.optim.Adam(base.parameters(), lr=0.008)
    events, trace, archive = [], [], []
    live = None
    attempted = 0
    candidate_updates = 0
    train_cpu = 0.0
    last_harm = None
    repair = None
    for i in range(LENGTH):
        started = time.process_time()
        tr, selection, validation = train[i], select[i], val[i]
        with torch.no_grad():
            pre = predict(base, archive, tr)
            error = float(sensory_loss(pre,tr[0][:,1:],tr[1]))
        update_residual(base, base_opt, tr, 0., 3)
        with torch.no_grad():
            tr_bg = predict(base, archive, tr)
            val_bg = predict(base, archive, validation)
        row = {"block": i, "weighted_prequential_mse": error}
        if live is not None:
            update_residual(live["model"], live["optimizer"], tr, tr_bg, 3)
            candidate_updates += 3
            with torch.no_grad():
                gain = increment(val_bg, out(live["model"], validation), validation)
            live["streak"] = live["streak"] + 1 if gain >= 0.012 else 0
            age = i - live["birth"]
            row["candidate_validation"] = {"kid": live["id"], "age": age, "gain": gain, "streak": live["streak"]}
            if live["streak"] == 3:
                snapshot = copy.deepcopy(live["model"]).eval().requires_grad_(False)
                anchor = copy.deepcopy(base).eval().requires_grad_(False)
                witness = tuple(t[:2].clone() for t in validation)
                with torch.no_grad():
                    witness_hash = byte_hash([out(snapshot, witness)])
                archive.append({"id": live["id"], "model": snapshot, "anchor": anchor, "witness": witness,
                                "witness_hash": witness_hash, "birth": live["birth"], "block": i})
                events.append({"event":"certify","kid":live["id"],"block":i,"gain":gain,"witness_sha256":witness_hash})
                live = None
            elif age >= 6:
                events.append({"event":"expire","kid":live["id"],"block":i,"gain":gain})
                live = None
        elif i >= 3 and i % 3 == 0 and i + 6 < LENGTH and error > 0.045:
            attempted += 1
            trial = Child(kind, seed("life_trial", root, i))
            opt = torch.optim.Adam(trial.parameters(), lr=0.009)
            update_residual(trial, opt, tr, tr_bg, 4)
            candidate_updates += 4
            gain = None
            if arm != "NoTrial":
                with torch.no_grad():
                    gain = increment(predict(base, archive, selection), out(trial, selection), selection)
            accepted = gain is None or gain >= 0.004
            record = {"event":"trial","kid":i,"block":i,"selection_gain":gain,"accepted":accepted,
                      "learned_state_sha256":byte_hash(trial.state_dict().values())}
            if accepted:
                if arm == "Reset":
                    trial = Child(kind, seed("life_reset", root, i))
                    opt = torch.optim.Adam(trial.parameters(), lr=0.009)
                live = {"id":i,"birth":i,"streak":0,"model":trial,"optimizer":opt}
                record["birth_state_sha256"] = byte_hash(trial.state_dict().values())
                record["birth_adam_steps"] = sorted({int(x["step"]) for x in opt.state.values()})
            events.append(record)
        if archive:
            anchor_record = archive[-1]
            with torch.no_grad():
                addition = out(anchor_record["model"], validation)
                anchor_base, current_base = out(anchor_record["anchor"], validation), out(base, validation)
                mask_measure = []
                for axis in range(3):
                    for sign in (-1,1):
                        option = (axis,sign)
                        mask = sign_mask(validation,option)
                        gain_old = increment(anchor_base,addition,validation,mask)
                        gain_new = increment(current_base,addition,validation,mask)
                        mask_measure.append((max(gain_old,gain_new), option, gain_old, gain_new))
                worse = min(mask_measure)
                row["witness"] = {"by_action_bin":mask_measure,
                                  "anchor_squared_error":float(sensory_loss(anchor_base,validation[0][:,1:],validation[1])),
                                  "base_squared_error":float(sensory_loss(current_base,validation[0][:,1:],validation[1])),
                                  "key":anchor_record["id"]}
            signal = (anchor_record["id"], worse[1]) if worse[0] < -0.008 else None
            if signal is not None and signal == last_harm and repair is None:
                repair = correction_diagnostic(kind, root, i, base, archive, tr, formerly, changed, worse[1], intervention)
                events.append({"event":"correction_trial","block":i,"kid":anchor_record["id"],"scope":worse[1]})
            last_harm = signal
        train_cpu += time.process_time()-started
        trace.append(row)
    with torch.no_grad():
        all_intact = all(check_witness(record) for record in archive)
        native = scores(predict(base,archive,changed),changed[0],query=False)
        source = scores(predict(base,archive,formerly),formerly[0],query=False)
    state = [{"id": r["id"], "weights": r["model"].state_dict(), "anchor":r["anchor"].state_dict(),
              "witness":r["witness"], "expected":r["witness_hash"]} for r in archive]
    addenda = None if repair is None else repair.pop("parameters")
    first = next((e["block"] for e in events if e["event"]=="certify"),None)
    return {"events":events,"curve":trace,"certificates":len(archive),"attempts":attempted,
            "first_cert_time":LENGTH if first is None else first,"cert_censored":first is None,
            "candidate_updates":candidate_updates,"train_cpu_seconds":train_cpu,"independent_changed":native,
            "independent_earlier":source,"witnesses_exact":all_intact,"repair":repair}, {"archive":state,"correction":addenda}


def life_bundle(family, root, directory):
    tr = [experience(family, root, 301, b, 8) for b in range(LENGTH)]
    selection = [experience(family, root, 321, b, 8) for b in range(LENGTH)]
    validation = [experience(family, root, 341, b, 12) for b in range(LENGTH)]
    earlier = experience(family, root, 371, 10, 32)
    later = experience(family, root, 381, 33, 32)
    ab = None
    if family in (DELAY, INTEGRATOR):
        lo = batch(family, root, 399, 33, 40, "changed", intervention=-0.58)
        hi = batch(family, root, 399, 33, 40, "changed", intervention=0.58)
        ab = prepared(lo), prepared(hi), hi[0][:,READ[0]+1]-lo[0][:,READ[0]+1]
    results, states = {}, {}
    for arm in ARMS:
        results[arm], states[arm] = run_life(family,root,arm,tr,selection,validation,earlier,later,ab)
    file = directory / f"{family}__{root}.pt"
    torch.save({"arms":states,"zero_state_each_episode":True},file)
    return {"arms":results,"checkpoint":{"file":file.name,"sha256":sha256_file(file)},
            "shared_lifetime_observations":sum(len(d[0])*STEPS for d in tr),
            "source_data_sha256":byte_hash(t for d in tr + selection + validation for t in d[:2])}
