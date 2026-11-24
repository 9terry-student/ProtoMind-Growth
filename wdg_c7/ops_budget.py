
"""Development-only staged receipt and bounded checkpoint-resume fixture."""
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic,process_time

from wdg01a.common import check, digest, encode


def verify(path, job, unit):
    data=json.loads(path.read_bytes())
    check(data["body"]["job"]==job and data["body"]["unit"]==unit,"checkpoint identity drift")
    check(digest(data["body"])==data["sha256"],"checkpoint damage")
    return data["body"]["result"]


def staged_run(directory, config, prepare, work, now=monotonic):
    """Keep prepare, work and checkpoint reserve under a single absolute cap."""
    total,prepare_cap,reserve=(config[n] for n in ("total","prepare_cap","reserve"))
    check(0<=reserve<total and 0<=prepare_cap<=total-reserve,"invalid budget")
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    start=now()
    start_cpu=process_time()
    job=digest(config)
    prepared=prepare()
    after_prepare,after_prepare_cpu=now(),process_time()
    remaining=max(0.,start+total-reserve-after_prepare)
    preparation={"wall":after_prepare-start,"cpu":after_prepare_cpu-start_cpu}
    record={"job":job,"preparation":preparation,"child_budget":remaining,"recipe_version":1,"units":[],
            "dispatch_written":False,"release_authorized":False}
    if preparation["wall"]>prepare_cap or remaining==0.:
        return {**record,"status":"WAIT_PREPARE_BUDGET"}
    for unit in config["units"]:
        path=directory/f"unit-{unit}.json"
        if path.exists():
            value=verify(path,job,unit)
            record["units"].append({"unit":unit,"source":"VERIFIED_CHECKPOINT","result":value,"wall":0.})
            continue
        left=start+total-reserve-now()
        if left<=0:
            return {**record,"status":"WAIT_CHECKPOINT_RESUME"}
        began,cpu=now(),process_time()
        value=work(prepared,unit,left)
        elapsed,cpu_elapsed=now()-began,process_time()-cpu
        if elapsed>left or now()>=start+total-reserve:
            return {**record,"status":"WAIT_CHILD_BUDGET","discarded_unit":unit,
                    "unverified_duration":{"wall":elapsed,"cpu":cpu_elapsed}}
        body={"job":job,"unit":unit,"result":value}
        with path.open("xb") as file:
            file.write(encode({"body":body,"sha256":digest(body)}))
        record["units"].append({"unit":unit,"source":"VERIFIED_NEW_UNIT","result":verify(path,job,unit),
                                "wall":elapsed,"cpu":cpu_elapsed,"checkpoint_sha256":sha256(path.read_bytes()).hexdigest()})
    return {**record,"status":"COMPLETED_SYNTHETIC_ONLY","total_wall":now()-start}
