"""Validate supplied directory observations and stage reservations, without I/O."""


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(record, keys):
    _require(type(record) is dict and all(type(k) is str for k in record)
             and set(record) == keys, "invalid record fields")


def _directory(record, suffix):
    _fields(record, {"kind", "symlink", "resolved", "expected", "device", "inode",
                     "mode", "owner", "caller", "writable", "searchable", "contents"})
    _require(type(record["kind"]) is str and record["kind"] == "dir"
             and record["symlink"] is False, "expected a directory, not a link")
    path = record["resolved"]
    _require(type(path) is str and type(record["expected"]) is str and path == record["expected"]
             and path.startswith("/") and path.endswith(suffix) and len(path) > len(suffix)
             and "\x00" not in path and not any(c.isspace() for c in path)
             and all(p not in ("", ".", "..") for p in path.split("/")[1:]),
             "invalid directory path")
    for field in ("device", "inode", "mode", "owner", "caller"):
        value = record[field]
        _require(type(value) is int and value >= 0, "invalid directory " + field)
    _require(record["inode"] > 0 and record["mode"] == 0o700
             and record["owner"] == record["caller"] and record["writable"] is True
             and record["searchable"] is True, "invalid directory identity or access")

    names = record["contents"]
    _require(type(names) is list, "expected a directory listing")
    for name in names:
        _require(type(name) is str and name not in ("", ".", "..") and name.isascii()
                 and all(c.isalnum() or c in "._-" for c in name), "invalid entry name")
    _require(names == sorted(set(names)), "unsorted or repeated directory entry")
    return path[:-len(suffix)]


def _outputs(stage, ids):
    reports = ("archive_receipts", "observed_cost", "resource_and_scope", "verification")
    return sorted([f"{stage}_{i}_D.zip" for i in ids]
                  + [f"{stage}_{report}.json" for report in reports])


def validate(stage, books):
    """Accept only a complete stage boundary with all destinations unoccupied."""
    _require(type(stage) is str and stage in ("mock", "pilot", "confirmatory"), "invalid stage")
    _fields(books, {"source", "destination", "reservation"})
    source, dest = books["source"], books["destination"]
    root = _directory(source, "/fkc153-machine")
    _require(_directory(dest, "/Lab/fkc153/results") == root, "different directory roots")
    _require(source["device"] == dest["device"] and source["caller"] == dest["caller"]
             and source["inode"] != dest["inode"], "incompatible directories")

    entries = source["contents"]
    pilot = _outputs("pilot", (1530001,))
    if stage == "mock":
        _require(not entries, "nonempty mock source")
        expected, existing = ["gate-proof"], []
    elif stage == "pilot":
        _require(entries == ["author-mocks.log", "gate-source"], "invalid pilot source")
        expected, existing = pilot, ["gate-proof"]
    else:
        required = {"gate-source", "logs", "pilot", "pilot-pack", "pilot-reports",
                    "pilot-acquisitions-1530001.json", "lock-frozen.json"}
        _require(required.issubset(entries), "incomplete confirmatory source")
        ids = range(1530002, 1530007)
        for name in entries:
            _require(not name.startswith("confirmatory") and name != "final-frozen.json"
                     and not any(str(i) in name for i in ids), "conflicting confirmatory source")
        expected, existing = _outputs("confirmatory", ids), ["gate-proof", *pilot]

    reserved = books["reservation"]
    _require(type(reserved) is list and all(type(n) is str for n in reserved)
             and reserved == expected, "invalid or unsorted reservation")
    present = dest["contents"]
    _require(all(n not in present and n + ".preparing" not in present for n in reserved),
             "occupied reservation")
    _require(present == existing, "unexpected destination contents")
    return True
