"""Read-only lifecycle queries, lossless compressed trace and indexed retrieval."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from track_b_origin.persistence import write_json


def build_index(folder):
    raw = folder/"trace.jsonl"
    compressed = folder/"trace.jsonl.gz"
    idx = defaultdict(list)
    exp = {}
    summary = []
    original_hash, restored_hash = sha256(), sha256()
    started = perf_counter()
    with raw.open("rb") as source, compressed.open("wb") as destination:
        with gzip.GzipFile(fileobj=destination, mode="wb", compresslevel=5, mtime=0, filename="") as out:
            while row := source.readline():
                offset = source.tell()-len(row)
                event = json.loads(row)
                original_hash.update(row)
                out.write(row)
                evidence = event["evidence"]
                ids = {event["cell_id"]} if event["cell_id"] is not None else set()
                if event["event"] == "EXPERIENCE_BLOCK":
                    for identity in evidence["ids"]:
                        if identity in exp:
                            raise ValueError(f"Duplicate evidence ID {identity}")
                        exp[identity] = offset
                if event["event"] == "CONCEPT_DECISION":
                    ids.update(c["cell_id"] for c in evidence["children"])
                    ids.update(c[0] for c in evidence["parents"])
                    summary.append(dict(offset=offset, ids=sorted(ids), structure=evidence["structure"],
                                        cycle=evidence["cycle"], decision=evidence["decision"]))
                for identity in ids:
                    idx[str(identity)].append(offset)
    write_json(folder/"index.json", dict(cell=idx, experience=exp))
    write_json(folder/"trace_summary.json", summary)
    build_seconds = perf_counter()-started
    started = perf_counter()
    with gzip.open(compressed, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            restored_hash.update(chunk)
    if restored_hash.digest() != original_hash.digest():
        raise ValueError("Compressed trace digest differs")
    first = next(iter(idx), None)
    scan_seconds, index_seconds = 0., 0.
    if first is not None:
        mark = perf_counter()
        with gzip.open(compressed, "rb") as stream:
            full = list(scan(stream, int(first)))
        scan_seconds = perf_counter()-mark
        mark = perf_counter()
        indexed = query(folder, "cell", first)
        index_seconds = perf_counter()-mark
        if full != indexed:
            raise ValueError("Indexed trace query differs")
    return dict(raw_bytes=raw.stat().st_size, gzip_bytes=compressed.stat().st_size,
                index_bytes=(folder/"index.json").stat().st_size, summary_bytes=(folder/"trace_summary.json").stat().st_size,
                sha256=original_hash.hexdigest(), build_seconds=build_seconds,
                verify_seconds=perf_counter()-started, scan_seconds=scan_seconds, index_seconds=index_seconds,
                indexed_cells=len(idx), indexed_experiences=len(exp))


def scan(stream, identity):
    for line in stream:
        row = json.loads(line)
        e = row["evidence"]
        if row["cell_id"] == identity or (row["event"] == "CONCEPT_DECISION" and
            (identity in [c["cell_id"] for c in e["children"]] or identity in [c[0] for c in e["parents"]])):
            yield row


def query(folder, field, identity):
    index = json.loads((folder/"index.json").read_text(encoding="utf-8"))[field]
    offsets = index.get(str(identity), [] if field=="cell" else None)
    if field=="experience":
        offsets = [offsets] if offsets is not None else []
    with (folder/"trace.jsonl").open("rb") as stream:
        records = []
        for offset in offsets:
            stream.seek(offset)
            records.append(json.loads(stream.readline()))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    selectors = parser.add_mutually_exclusive_group(required=True)
    selectors.add_argument("--cell", type=int)
    selectors.add_argument("--experience")
    args = parser.parse_args()
    field, value = ("cell", args.cell) if args.cell is not None else ("experience", args.experience)
    print(json.dumps(query(args.folder, field, value), indent=2))


if __name__ == "__main__":
    main()
