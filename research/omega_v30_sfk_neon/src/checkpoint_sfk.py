"""Verify stored CPU checkpoints and rerun recorded functional evaluations."""
import json
import torch
from core_sfk import Child, Parent
from life_sfk import out
from run_sfk import STUDY, byte_hash, feature, prepared, scores, sha256_file, atomic_write_json
from world_sfk import batch

torch.set_num_threads(1)
root_dir = STUDY / "runs"
result = {"files": {}, "witnesses": 0, "replayed_holdout_scores": 0}
with torch.no_grad():
    for folder in sorted(root_dir.iterdir()):
        for file in sorted(folder.glob("*.pt")):
            receipt = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
            digest = sha256_file(file)
            assert digest == receipt["checkpoint"]["sha256"], file
            state = torch.load(file, map_location="cpu", weights_only=True)
            r = {"sha256": digest, "witnesses": 0, "replayed_holdout_scores": 0}
            if folder.name in ("sfkLife001", "sfkK1X003"):
                for arm, group in state["arms"].items():
                    kind = "trace" if arm == "FunctionContinue" else "state"
                    model = Child(kind, receipt["root"]).eval().requires_grad_(False)
                    for rev in group["archive"]:
                        model.load_state_dict(rev["weights"])
                        assert byte_hash([out(model, rev["witness"])]) == rev["expected"], (file, arm, rev["id"])
                        r["witnesses"] += 1
            if folder.name == "sfkRep001":
                parent = Parent("state", receipt["root"]).eval()
                parent.load_state_dict(state["parents"]["predictive"])
                item = prepared(batch(receipt["family"], receipt["root"], 249, 0, 64))
                assert byte_hash(item[:2]) == receipt["test_hash"], file
                bus = feature({"predictive": parent}, "predictive", item, (receipt["root"], -2))[0]
                for arm, weights in state["children"].items():
                    child = Child("state", receipt["root"]).eval()
                    child.load_state_dict(weights)
                    def predict(state):
                        return scores(child(item[0],item[1],state,item[2]),item[0])
                    actual = predict(bus if arm in ("PredictiveState","Restored") else None)
                    assert actual == receipt["arms"][arm]["curve"][-1]["native"], (file, arm)
                    r["replayed_holdout_scores"] += 1
            result["witnesses"] += r["witnesses"]
            result["replayed_holdout_scores"] += r["replayed_holdout_scores"]
            result["files"][file.relative_to(STUDY).as_posix()] = r
result["checkpoint_count"] = len(result["files"])
atomic_write_json(STUDY / "reports/checkpoint_readback.json", result)
print(result["checkpoint_count"], result["witnesses"], result["replayed_holdout_scores"])
