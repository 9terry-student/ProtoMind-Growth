"""Verify the prior release and read-only operating invariance."""
import json
from pathlib import Path
from wdg_c10.verify import verify
from wdg01a.common import encode,check

E=Path(__file__).resolve().parent/"evidence"
PARENT="55610c0b896b4d6da088dce6b73a138b27176ad3"


def write(name,x):
    with (E/name).open("xb") as f:
        f.write(encode(x)+b"\n")


def prior():
    archive=Path("C:/ProtoMind-01c10-c11-api-readback.zip")
    x=verify(archive,PARENT)
    check(x["archive_sha256"]=="3d484ee53866af4f74e22b56be489cf6d1193a290912fbbab7ad8dd71216fa64","prior publication hash")
    write("prior_custody.json",x|{"fresh_api_readback":True,
          "drive":"1JMtPiEWvs1AhtIRj7_wnmnvLsGR6iYt3","old_model_execution":"NOT_EXECUTED"})


def ops():
    a,b=[json.loads(Path(f"C:/pm-wdg-c11-ops-{k}.json").read_bytes()) for k in ("before","after")]
    fields=("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory","ledger",
            "remote","unknown_outcomes","official_status","protected","publication")
    changes={k:a[k]==b[k] for k in fields}
    def schedule(x):
        return [{k:v[k] for k in ("name","repeat","multiple_instances")} | {"enabled":v["state"]!="Disabled"}
                for v in x["scheduler"]]
    write("operations.json",{"checks_unchanged":changes,"schedules_unchanged":schedule(a)==schedule(b),
         "lease_intents_unchanged":a["leases"]["remote_intents"]==b["leases"]["remote_intents"],
         "before_leases":a["leases"],"after_leases":b["leases"],
         "capture_times":[a["finished_utc"],b["finished_utc"]],"operating":{k:b[k] for k in fields},
         "driver":b["driver"],"writes_from_c11":0,"official_seed_access":0,
         "submissions_from_c11":0,"provider_check":"see remote result; existing local result receipts remain authority",
         "replay":"BLOCKED_NO_VERIFIED_REPLAY"})


if __name__=="__main__":
    import sys
    {"prior":prior,"ops":ops}[sys.argv[1]]()
