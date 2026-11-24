
"""Capture exact cached diagnostic and real timed synthetic budget resources."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from wdg_c6.recovery_probe import inspect_cache
from wdg_c6.watchdog import match_wall_envelope
from wdg_c7.audit import read,save
from wdg_c7.ops_budget import staged_run

snap=read(Path("C:/pm-wdg-c7-ops-after.json"))
observed={}
for row in snap["remote"]:
    folder=Path(row["intent"]["path"]).parent
    actual=inspect_cache(folder,row["provider"])
    watchdog=match_wall_envelope(read(folder/"PACKAGE.json"),read(folder/"COLLECTED.json"))
    observed[row["attempt"]+"/"+row["role"]]={**actual,"watchdog":watchdog}
a=observed["attempt-2/remote-primary"]
b=observed["attempt-2/remote-replay"]
assert a["bindings"]==b["bindings"] and a["verified_child"] and not b["verified_child"]
assert b["watchdog"]["diagnostic_exact_match"]
with TemporaryDirectory() as temp:
    cfg={"total":2.0,"prepare_cap":.5,"reserve":.15,"units":[1,2]}
    def prepare():
        sleep(.02)
        return [1,2,3]
    def work(data,unit,_remaining):
        assert _remaining>0
        sleep(.01)
        return sum(data)*unit
    first=staged_run(temp,cfg,prepare,work)
    retry=staged_run(temp,cfg,prepare,lambda *_: (_ for _ in ()).throw(RuntimeError("duplicate")))
    assert first["status"]==retry["status"]=="COMPLETED_SYNTHETIC_ONLY"
    assert all(u["source"]=="VERIFIED_CHECKPOINT" for u in retry["units"])
save("operations_recovery.json",{"observed":observed,"initialization_vs_compute_wall_for_v1":"UNVERIFIED",
      "synthetic_measured_initial_and_child":first,"synthetic_resume":retry,
      "status":"BLOCKED_NO_VERIFIED_REPLAY","test_count":6,"operational_writes":0,"submissions":0})
