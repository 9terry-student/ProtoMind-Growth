"""Read-only recovery of the experience and candidate data paths from JSONL."""
import argparse
import json
from pathlib import Path


def audit(trace):
    transitions, approval, proposals = {}, [], []
    trained = set()
    for line in Path(trace).open(encoding="utf-8"):
        row = json.loads(line)
        ev, i = row["evidence"], row["experience_id"]
        if row["event"] == "TRANSITION":
            if i in transitions:
                raise ValueError("Duplicate transition")
            transitions[i] = ev
        elif row["event"] == "WORLD_MODEL_UPDATED":
            trained.update(ev["train_ids"])
        elif row["event"] == "CONCEPT_PROPOSED":
            proposals.append((row["step"], ev))
        elif row["event"] == "CONCEPT_DECISION":
            approval.append(ev)
    if any(transitions[i]["role"] != "train" for i in trained):
        raise ValueError("Train provenance mismatch")
    for _, proposal in proposals:
        if any(transitions[i]["role"] != "fit" for i in proposal["cell"]["fit_experiences"]):
            raise ValueError("Fit provenance mismatch")
    all_approval = set()
    for item in approval:
        for role, split in item.get("splits", {}).items():
            ids = split["ids"]
            if trained.intersection(ids) or set(item["cell"]["fit_experiences"]).intersection(ids):
                raise ValueError("Approval provenance overlaps with training or fitting")
            for i in ids:
                online = i in transitions
                if (item["source"] == "external") == online or (online and transitions[i]["role"] != role):
                    raise ValueError("Approval source or role mismatch")
            all_approval.update(ids)
    return dict(transitions=len(transitions), trained=len(trained), proposals=len(proposals),
                approval_decisions=len(approval), approval_rows=len(all_approval),
                targeted=sum(e["decision"]["rule"] == "candidate_test" for e in transitions.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    print(json.dumps(audit(parser.parse_args().trace), indent=2))
