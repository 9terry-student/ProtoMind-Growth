"""Append one entry to registry_r008/R008_DESIGN_LOG.json (existing entries are never changed).
usage: python scripts_r008/design_log.py ID "decision" "reason" "evidence" [applies_to]
utc = machine UTC at writing; the binding time is the first git commit containing the entry (R006 O-R6-1)."""
import datetime, json, os, sys
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "registry_r008", "R008_DESIGN_LOG.json")
d = json.load(open(P, encoding="utf-8")) if os.path.exists(P) else dict(study="NOUS-JEPA-FOUNDATION-008", rule="append-only; binding time = first commit containing the entry", entries=[])
ids = {e["id"] for e in d["entries"]}
if sys.argv[1] in ids:
    sys.exit("entry exists: " + sys.argv[1])
d["entries"].append(dict(id=sys.argv[1], utc_written=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         decision=sys.argv[2], reason=sys.argv[3], evidence=sys.argv[4], applies_to=(sys.argv[5] if len(sys.argv) > 5 else "")))
json.dump(d, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("appended", sys.argv[1])
