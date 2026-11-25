"""Prior archive and local read-only operational custody."""
import json
from pathlib import Path
from wdg_c12.verify import archive
from wdg01a.common import check,encode

BASE="a7074825c53e57ca8ed0a3b58ee53878472c218d"
E=Path(__file__).resolve().parent/"evidence"


def save(name,x):
    with (E/name).open("xb") as f:
        f.write(encode(x)+b"\n")


def prior():
    p=Path("C:/ProtoMind-01c12-c13-api-readback.zip")
    v=archive(p,BASE)
    check(v["archive_sha256"]=="02349fcac7729583be8a97f384410434e7bbcfe84ece5e015d5f9e8f97414236","parent hash")
    save("prior_custody.json",v|{"api_redownload":True,"drive_id":"1_1mUes8rqGhgPFMa_GSGVWW6anys6G8X",
                                "old_roots_reexecuted":0,"preserve_old_restore_failures":True})


def ops():
    a,b=[json.loads(Path(f"C:/pm-wdg-c13-ops-{k}.json").read_bytes()) for k in ("before","after")]
    names=("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory",
           "ledger","remote","unknown_outcomes","official_status","protected","publication")
    def sched(doc):
        return [{k:x[k] for k in ("name","repeat","multiple_instances")} | {"enabled":x["state"]!="Disabled"}
                for x in doc["scheduler"]]
    save("operations.json",{"protected_identical":{k:a[k]==b[k] for k in names},
              "schedule_identical":sched(a)==sched(b),"remote_intents_identical":a["leases"]["remote_intents"]==b["leases"]["remote_intents"],
              "lease_state_counts":[a["leases"]["states"],b["leases"]["states"]],"observed":{k:b[k] for k in names},
              "timestamps":[a["finished_utc"],b["finished_utc"]],"driver":b["driver"],"provider_requery":"NOT_EXECUTED",
              "new_submissions":0,"operations_mutations":0,"official_runs":0})


if __name__=="__main__":
    import sys
    {"prior":prior,"ops":ops}[sys.argv[1]]()
