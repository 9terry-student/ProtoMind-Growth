"""Read an Origin JSONL journal and reconstruct proposal/decision timelines."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def inspect(path, cell_id=None):
    by_exp, by_cell = defaultdict(list), defaultdict(list)
    counts = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            counts[row["event"]] += 1
            if row["experience_id"] is not None:
                by_exp[row["experience_id"]].append(row)
            if row["cell_id"] is not None:
                by_cell[row["cell_id"]].append(row)
    required = {"OBSERVATION", "PREDICTION", "ACTION_SELECTED", "ACTION_EXECUTED", "PREDICTION_ERROR"}
    paths = [rows for rows in by_exp.values() if any(r["event"] == "ACTION_EXECUTED" for r in rows)]
    traceable = sum(required <= {r["event"] for r in rows} for rows in paths)
    details = {}
    for identity in ([cell_id] if cell_id is not None else sorted(by_cell)):
        rows = by_cell.get(identity, [])
        proposals = [row for row in rows if row["event"] == "CONCEPT_PROPOSED"]
        fit_ids = {i for row in proposals for i in row["evidence"]["cell"]["fit_experiences"]}
        details[identity] = dict(counts=dict(Counter(r["event"] for r in rows)),
                                 fit_ids=len(fit_ids), fit_ids_linked=len(fit_ids & by_exp.keys()),
                                 lifecycle=[row for row in rows if row["event"] in {
                                     "CONCEPT_PROPOSED", "CONCEPT_VALIDATED", "CONCEPT_APPROVED",
                                     "CONCEPT_REJECTED", "CONCEPT_REVISED", "CONCEPT_RETIRED"}])
        if cell_id is not None:
            details[identity]["fit_trace"] = {i: by_exp[i] for i in sorted(fit_ids)}
            details[identity]["usage"] = [row for row in rows if row["event"] in {
                "CONCEPT_ACTIVATED", "CONCEPT_REUSED", "ACTION_SELECTED", "PREDICTION_ERROR"}]
    return dict(counts=dict(counts), traceable=traceable, executed=len(paths), cells=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--cell", type=int)
    args = parser.parse_args()
    print(json.dumps(inspect(args.trace, args.cell), indent=2))

