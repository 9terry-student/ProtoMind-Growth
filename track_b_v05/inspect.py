"""Read-only evidence join. Gzip seeks use indexed uncompressed offsets."""
import argparse
import gzip
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect(folder, identity=None, revision=None, experience=None, target=None, node=None):
    if experience is not None:
        root = folder/target if target else folder
        offset = read(root/"experience_index.json")[experience]
        with gzip.open(root/"experience.jsonl.gz", "rb") as f:
            f.seek(offset)
            entry = json.loads(f.readline())
        if entry["id"] != experience:
            raise ValueError("Experience index mismatch")
        return entry
    if target:
        return read(folder/"transfer.json")[target]
    graph = read(folder/"functional_graph.json")
    lineage = read(folder/"node_lineage.json")
    if node is not None:
        return dict(node=[c for c in lineage["proposals"] if c["cell"]["cell_id"]==node],
                    snapshots=[c for c in lineage["snapshots"] if c["cell_id"]==node],
                    edges=[e for e in graph["edges"] if node in (e["source"][0],e["target"][0])])
    if identity is None:
        return dict(lineage=lineage, functional=graph)
    edges = [e for e in graph["edges"] if e["identity"]==identity and
             (revision is None or e["revision"]==revision)]
    if not edges:
        raise KeyError(identity)
    return dict(edges=edges,
                endpoint_nodes=[c for c in lineage["snapshots"]
                  if any([c["cell_id"],c["revision"]] in (e["source"],e["target"]) for e in edges)],
                events=[e for e in graph["events"] if e["edge"][0]==identity],
                audit=[e for e in read(folder/"edge_audit.json")["graph"]["edges"] if e["edge"][0]==identity],
                interventions=[e for e in graph["interventions"] if e["edge"][0]==identity],
                plans=[r for r in read(folder/"planning.json") if
                       identity in r["arms"]["graph"]["edges"] or f"mask:{identity}" in r["arms"]],
                transfer={kind:[e for e in data["revisions"] if e["identity"]==identity]
                          for kind,data in read(folder/"transfer.json").items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--edge", type=int)
    parser.add_argument("--revision", type=int)
    parser.add_argument("--experience")
    parser.add_argument("--target")
    parser.add_argument("--node", type=int)
    a = parser.parse_args()
    print(json.dumps(inspect(a.folder,a.edge,a.revision,a.experience,a.target,a.node), indent=2))
