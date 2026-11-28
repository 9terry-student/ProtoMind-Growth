"""Descriptive common CPU-cap readback from measured prefixes of matching tapes."""
from common_mdi import DEV, STUDY, np, roots, write_json
from world_mdi import CELLS

RUN = STUDY/"runs"/"mdiRep002"
OUT = STUDY/"reports"/"CPU_CAP_READBACK.json"
# Windows process timestamps on this host appear in 15.625ms increments.
CAPS=(15_625_000,31_250_000,46_875_000,62_500_000)
MODES={"ACI Direct":(0,1),"SoftMemory":(1,2),"WindowDirect":(3,4),"MDI":(4,5)}
end = DEV["change"]+96


def main():
    result={}
    for r in roots("replication"):
        for f in CELLS:
            with np.load(RUN/f"{f}__{r}.npz",allow_pickle=False) as d:
                truth=d["panel_truth"][end]
                cpu=d["cpu_curve"]
                panel=d["panel_prediction"]
                for cap in CAPS:
                    entries=result.setdefault(str(cap),{k:[] for k in MODES})
                    for a,(idx,cost_col) in MODES.items():
                        eligible=np.flatnonzero((cpu[:,0]<end)&(cpu[:,cost_col]<=cap))
                        if not len(eligible):
                            entries[a].append([float(np.mean(truth**2)),0,0])
                            continue
                        k=eligible[-1]
                        entries[a].append([float(np.mean((panel[k,:,idx]-truth)**2)),
                                           int(cpu[k,0]), int(cpu[k,cost_col])])
    table={cap:{arm:dict(zip(("panel_mse_at_624","mean_rows_before_prediction","mean_measured_cpu_ns"),
                             np.mean(v,axis=0).tolist())) for arm,v in methods.items()}
           for cap,methods in result.items()}
    write_json(OUT,{"type":"descriptive retrospective prefix comparison",
                    "limits":"Common measured CPU ceilings, not equal realized CPU. Per-arm observed prefixes may differ. "
                             "Conservative cost includes the last recorded eight-row update. Nothing learns from the evaluator panel.",
                    "target_observation":end,"worlds":CELLS,"roots":48,"caps_cpu_ns":table})


if __name__=="__main__":
    main()
