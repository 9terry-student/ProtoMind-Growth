"""Compare archived Linux stream and evaluator signature to the Windows audit replay."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import zipfile

from common_aci import STUDY, dump, np, sha
import active_sri as sri


def check(folder):
    cpu=folder/"SRI_CPU_DEV.zip"
    data=json.loads((STUDY/"reports/sri_audit_original.json").read_bytes())
    results=[]
    with tempfile.TemporaryDirectory(prefix="aci-audit-") as tmp:
        joined=Path(tmp)/"historic.zip"
        with joined.open("wb") as out:
            for part in sorted(folder.glob("SRI_CHECKPOINTS.zip.part*")):
                with part.open("rb") as reader:
                    shutil.copyfileobj(reader,out,1024*1024)
        assert sha(joined)==data["checkpoint_reassembly"]["expected"]
        with zipfile.ZipFile(joined) as ck, zipfile.ZipFile(cpu) as raw:
            for audited in data["instrumented"]:
                ident=f"{audited['family']}__{audited['root']}"
                path=next(n for n in ck.namelist() if n.endswith(f"sriActiveRep001/{ident}.npz"))
                raw_path=next(n for n in raw.namelist() if n.endswith(f"sriActiveRep001/{ident}.json"))
                original=json.loads(raw.read(raw_path))
                local=Path(tmp)/"sample.npz"
                local.write_bytes(ck.read(path))
                assert sha(local)==original["checkpoint"]["sha256"]
                with np.load(local,allow_pickle=False) as q:
                    ox,oy=q["Inquiry/x"],q["Inquiry/y"]
                w=sri.ActiveWorld(audited["family"],audited["root"])
                c, _, _, actions, x, y=sri.run_policy(w,"Inquiry")
                archived=original["policies"]["Inquiry"]
                event=lambda chain:[(r["event"],r["seen"],r.get("kept",r.get("explanation"))) for r in chain]
                report={"case":ident,"checkpoint_sha_match":True,
                        "historic_training_hash_matches_archive":sri.array_hash([ox,oy])==archived["train_sha"],
                        "windows_chain_exact_signature":event(c.chain)==event(archived["chain"]),
                        "windows_action_exact":bool(np.array_equal(x[:,4],ox[:,4])),
                        "windows_max_x_error":float(np.max(np.abs(x-ox))),
                        "windows_max_y_error":float(np.max(np.abs(y-oy))),
                        "historic_terminal_recoveries":sum(s["recovered"] for s in archived["segments"] if s["recurrent"]),
                        "windows_full_catalog_recoveries":audited["all_entry_recovery"],
                        "window_jump_counts":[[s["old"]["observations"],s["corrected"]["observations"]]
                                               for s in audited["replays"]]}
                results.append(report)
    return results


if __name__=="__main__":
    out=STUDY/"reports/sri_checkpoint_readback.json"
    if out.exists():
        raise FileExistsError(out)
    result=check(Path(sys.argv[1]))
    dump(out,result)
    for r in result:
        print({k:v for k,v in r.items() if k!="window_jump_counts"})
