"""Check the six mock storage receipts, not the files or their meanings."""


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(obj, names):
    _check(type(obj) is dict and len(obj) == len(names)
           and all(type(k) is str and k in names for k in obj), "wrong receipt fields")


def _card(card):
    _fields(card, ("bytes", "sha256"))
    size, digest = card["bytes"], card["sha256"]
    _check(type(size) is int and 1 <= size <= 65536, "invalid byte count")
    _check(type(digest) is str and len(digest) == 64
           and all(c in "0123456789abcdef" for c in digest), "invalid SHA256")
    return size, digest


def _identity(obj):
    device, inode = obj["device"], obj["inode"]
    _check(type(device) is int and device >= 0 and type(inode) is int and inode > 0,
           "invalid device or inode")
    return device, inode


def verify(records):
    """Require the ordered hardlink and atomic-write postconditions."""
    names = ("mock_17_D.zip", "mock_18_D.zip", "mock_19_D.zip",
             "mock_archive_receipts.json", "mock_resource_and_scope.json",
             "mock_verification.json")
    keys = ("name", "kind", "planned", "returned", "device", "inode", "links",
            "parent_sync", "tmp_absent", "unchanged", "origin")
    _check(type(records) is list and len(records) == len(names), "wrong receipt count")
    common = None
    inodes, hashes = set(), set()
    for i, row in enumerate(records):
        _fields(row, keys)
        _check(type(row["name"]) is str and row["name"] == names[i], "wrong name or order")
        kind, links = ("hardlink", 2) if i < 3 else ("atomic", 1)
        _check(type(row["kind"]) is str and row["kind"] == kind
               and type(row["links"]) is int and row["links"] == links,
               "wrong kind or link count")
        _check(all(row[k] is True for k in ("parent_sync", "tmp_absent", "unchanged")),
               "storage postcondition not met")
        device, inode = _identity(row)
        if common is None:
            common = device
        _check(device == common and inode not in inodes, "device change or inode collision")
        inodes.add(inode)

        # Validate each copy before comparison: True == 1 in ordinary dict equality.
        planned = _card(row["planned"])
        _check(_card(row["returned"]) == planned, "returned bytes differ from plan")
        origin = row["origin"]
        if kind == "atomic":
            _check(origin is None, "unexpected atomic origin")
            continue
        _check(planned[1] not in hashes, "repeated ZIP digest")
        hashes.add(planned[1])
        _fields(origin, ("device", "inode", "nlink_before", "nlink_after", "source"))
        _check(_identity(origin) == (device, inode), "wrong hardlink identity")
        _check(type(origin["nlink_before"]) is int and origin["nlink_before"] == 1
               and type(origin["nlink_after"]) is int and origin["nlink_after"] == 2,
               "wrong hardlink transition")
        _check(_card(origin["source"]) == planned, "source bytes differ from plan")
    return True
