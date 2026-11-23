"""Independently verify published 01b archives without rerunning an experiment."""
import argparse
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from wdg01a.common import check, digest, encode
from wdg01b.vendor.inquiry_core import InquiryCore, digest as native_digest

ROOT = Path("wdg01b")
FREEZE = "75b564ec37967009d8deccd5447e568855e4f9d8"


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def local(path):
    records = {name: read(path / f"{name}.json") for name in (
        "registration_readback", "sealed_predictions", "revealed", "summary")}
    records["episodes"] = {p.name: read(p) for p in sorted((path/"private").glob("training-*.json"))}
    return records


def verify(records):
    design = read(ROOT/"design.json")
    prereg = records["registration_readback"]
    check(prereg == json.loads(subprocess.check_output(
        ["git","show",f"{FREEZE}:wdg01b/preregistered.json"])), "pre-run commit changed")
    for path, fingerprint in prereg["code_sha256"].items():
        check(sha(Path(path).read_bytes()) == fingerprint, f"source drift {path}")
    boxed = records["sealed_predictions"]
    lock = boxed["lock"]
    seal = boxed["sha256"]
    check(digest(lock) == seal and digest(prereg) == lock["preregistration_sha256"], "prediction seal")
    t0 = datetime.fromisoformat(prereg["designed_at"])
    t1 = datetime.fromisoformat(lock["frozen_at"])
    t2 = datetime.fromisoformat(records["revealed"]["at"])
    check(t0 < t1 < t2, "nonprospective outcome")
    claims, candidates, effect, no_gain = 0, 0, 0, 0
    namespaces = set()
    episodes = 0
    for world, _, _ in design["worlds"]:
        revealed = records["revealed"]["worlds"][world]
        check(revealed["lock_sha256"] == seal, "bad evaluator receipt")
        for arm in design["arms"]:
            episode = records["episodes"][f"training-{world}-{arm}.json"]
            episodes += 1
            rows = episode["trace"]
            init = episode["identity"]
            check(init["state"]["revision"] == 0 and not init["private_visible"], "initial evidence")
            check(init["source_sha256"] == prereg["code_sha256"]["wdg01b/vendor/inquiry_core.py"],
                  "runtime source")
            namespaces.add((init["pid_ns"], init["mount_ns"]))
            plan = lock["predictions"][world][arm]
            check(len(rows)==design["warm"]+design["adaptive"] and
                  digest(episode["contexts"])==plan["contexts_sha256"]==revealed["context_sha256"]
                  and digest(rows)==plan["trace_sha256"], "training or forecast trace")
            check(all(len(x["actions"]) > 1 for x in episode["contexts"]), "single-step overlap")
            for index, row in enumerate(rows):
                pre = row["decision"]["before"]
                if arm == "STRONG_GENERAL_LEARNER":
                    continue
                r = row["decision"]["decision"]
                clone = InquiryCore.restore(pre)
                context = row["before_observation"]
                make = index >= design["warm"] and arm in (
                    "CORE_SELF_QUESTION","QUESTION_REMOVED","QUESTION_REPLACED")
                regenerated = clone.prepare(context["observation"],index,generate=make)
                check(regenerated["questions"] == r["questions"] and
                      regenerated["state_sha256"] == r["state_sha256"], "question derivation mismatch")
                regenerated_decision = clone.act(r["policy"],r["draw"],r["effective"])
                check(regenerated_decision == r, "policy decision mismatch")
                result = clone.observe(row["after_observation"]["observation"])
                check(result == row["update"], "evidence update mismatch")
                expected = (episode["final_state"] if index+1==len(rows)
                            else rows[index+1]["decision"]["before"])
                check(native_digest(clone.checkpoint()) == result["post_state_sha256"]
                      == native_digest(expected), "knowledge provenance chain")
                if arm=="CORE_SELF_QUESTION":
                    candidates += len(r["questions"])
                    if result["executed_question_id"]:
                        claims += 1
                        effect += row["decision"]["same_state_controls"]["removed"]["action"] != r["action"]
            if arm=="CORE_SELF_QUESTION":
                no_gain += records["summary"]["research"]["fixed_fixture_results"][world][arm][
                    "question_steps_with_no_heldout_gain"]
    check(episodes==len(records["episodes"]) and len(namespaces)>1, "missing role evidence")
    # Namespace inode numbers can be recycled once a worker exits. The run compares live roles concurrently.
    return {"episodes":episodes,"observed_namespace_pairs":len(namespaces),
            "native_candidates":candidates,"attested_question_use_events":claims,
            "same_state_removal_changed_action":effect,"question_steps_with_no_heldout_gain": no_gain,
            "lock":seal,"approved_scope":"execution provenance within externally designed threshold grammar"}


def science(records):
    per_episode = {name: {key: value[key] for key in ("trace","final_state","contexts")}
                   for name,value in records["episodes"].items()}
    worlds = {k: {n:d[n] for n in ("outcomes","kind","context_sha256")}
              for k,d in records["revealed"]["worlds"].items()}
    metrics = records["summary"]["research"].copy()
    metrics["fixed_fixture_results"] = {
        w:{a:{k:v for k,v in metrics.items() if k not in ("cpu_ns","adaptive_cpu_ns","maxrss_kib")}
           for a,metrics in agents.items()} for w,agents in metrics["fixed_fixture_results"].items()}
    return per_episode, records["sealed_predictions"]["lock"]["predictions"], worlds, metrics


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("archives",nargs=2,type=Path)
    ap.add_argument("--export",type=Path)
    args=ap.parse_args()
    records=[read_gzip(p) if p.is_file() else local(p) for p in args.archives]
    reports=[verify(r) for r in records]
    check(science(records[0]) == science(records[1]),"primary/replay scientific mismatch")
    data={"primary":reports[0],"replay":reports[1],"identical_scientific_payload":True,
          "resources":[r["summary"]["resources"] for r in records]}
    if args.export:
        for label,value in zip(("primary","replay"), records):
            target=args.export/f"{label}_raw.json.gz"
            with target.open("xb") as handle:
                handle.write(gzip.compress(encode(value),mtime=0))
        for label,value in [("verification",data),("primary_summary",records[0]["summary"])]:
            with (args.export/f"{label}.json").open("x",encoding="utf-8") as handle:
                json.dump(value,handle,indent=2)
                handle.write("\n")
    print(json.dumps(data,indent=2))


def read_gzip(path):
    return json.loads(gzip.decompress(path.read_bytes()))


if __name__=="__main__":
    main()
