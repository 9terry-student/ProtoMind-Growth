"""Record the failed automatic wrapper and precise explicit replay invocations, no retraining."""
from pathlib import Path
from hashlib import sha256
import sys,json
from fkc046.run import blob
from fkc053.verify import need
from ..archive import put_atomic
from ..source import ROOT,plan_for

def bind(home):
    p=plan_for("confirmatory");entries=[]
    for s in p["seeds"]:
        pair=[]
        for stem in ("confirmatory-both","adjudicate"):
            path=home/"logs"/f"{stem}-{s}"
            data=path.read_bytes()
            note=data.replace(str(ROOT.parent).encode(),b"<CHECKOUT>").replace(sys.executable.encode(),b"<PYTHON>")
            if stem=="confirmatory-both":
                need(b"fkc093.replay" in note and b"invalid choice: 'G'" in note and
                     b"SEALED " in note and b"RECONSTRUCTED"not in note,"unexpected automatic failure")
            else:need(note.count(b"RECONSTRUCTED")==3 and b"VERIFIED " in note,"incomplete explicit replay")
            pair.append({"original_sha256":sha256(data).hexdigest(),"record":note.decode()})
        entries.append({"seed":s,"acquisition_and_cli_rejection":pair[0],"explicit_replay_and_score":pair[1]})
    put_atomic(ROOT/"retrospective"/"launcher_evidence.json",blob({"records":entries,
         "meaning":"Automatic convenience dispatch named the earlier replay CLI and exited at argument parsing. No replay, acquisition, semantic check or decision was performed by the mistaken invocation. The correct frozen per-arm modules were each run explicitly in the same order as in calibration. No change to a locked file or criterion."})+b"\n")
if __name__=="__main__":bind(Path(sys.argv[1]))
